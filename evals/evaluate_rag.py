"""Automated RAG evaluation runner against a live VeriRag HTTP instance."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from backend.config import get_settings
from backend.evaluator import load_eval_config, score_single_interaction

SAMPLE_DEPT_MAP = {
    "IT_Security_Policy.pdf": "IT",
    "HR_Leave_and_Remote_Work_SOP.docx": "HR",
    "Vendor_Procurement_Guidelines.md": "Procurement",
    "API_Integration_Handbook.txt": "Engineering",
}


def seed_sample_docs(client: httpx.Client, admin_token: str) -> None:
    docs_resp = client.get("/api/documents")
    docs_resp.raise_for_status()
    existing_names = {d["document_name"] for d in docs_resp.json().get("documents", []) if d["status"] == "ready"}

    sample_dir = Path(__file__).resolve().parent.parent / "sample_docs"
    headers = {"X-Admin-Token": admin_token} if admin_token else {}
    for file_path in sorted(sample_dir.iterdir()):
        if not file_path.is_file() or file_path.name in existing_names:
            continue
        dept = SAMPLE_DEPT_MAP.get(file_path.name, "General")
        with open(file_path, "rb") as f:
            resp = client.post(
                "/api/documents",
                headers=headers,
                files={"file": (file_path.name, f, "application/octet-stream")},
                data={"department": dept},
                timeout=120.0,
            )
            resp.raise_for_status()


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(p * (len(s) - 1))))
    return round(s[idx], 2)


def run_benchmark(
    api_url: str,
    admin_token: str,
    config_path: Optional[Path] = None,
    skip_judge: bool = False,
) -> Dict[str, Any]:
    config = load_eval_config(config_path)
    cases = config.get("cases", [])
    settings = get_settings()

    with httpx.Client(base_url=api_url.rstrip("/"), timeout=60.0) as client:
        seed_sample_docs(client, admin_token)

        per_case_results: List[Dict[str, Any]] = []
        latencies_total: List[float] = []
        latencies_retrieval: List[float] = []
        latencies_rerank: List[float] = []
        latencies_generation: List[float] = []

        app_input_tokens = 0
        app_output_tokens = 0
        app_cost_usd = 0.0
        judge_input_tokens = 0
        judge_output_tokens = 0
        judge_cost_usd = 0.0

        for case in cases:
            cid = case["id"]
            payload = {
                "question": case["question"],
                "department": case.get("filters", {}).get("department"),
                "document_ids": case.get("filters", {}).get("document_ids"),
            }
            case_record: Dict[str, Any] = {
                "id": cid,
                "category": case["category"],
                "question": case["question"],
                "expected_abstention": case["expected_abstention"],
                "error": None,
            }
            try:
                resp = None
                for attempt in range(3):
                    try:
                        resp = client.post("/api/chat", json=payload)
                        if resp.status_code == 503 and attempt < 2:
                            time.sleep(5.0 * (attempt + 1))
                            continue
                        resp.raise_for_status()
                        break
                    except httpx.TransportError:
                        if attempt < 2:
                            time.sleep(2.0)
                            continue
                        raise
                assert resp is not None
                data = resp.json()

                actual_output = data["answer"]
                abstained = bool(data["abstained"])
                citations = data.get("citations", [])
                evidence = data.get("evidence", [])
                telemetry = data.get("telemetry", {})
                stage_times = telemetry.get("stage_times", {})

                latencies_total.append(float(stage_times.get("total_ms", 0.0)))
                latencies_retrieval.append(float(stage_times.get("retrieval_ms", 0.0)))
                latencies_rerank.append(float(stage_times.get("rerank_ms", 0.0)))
                latencies_generation.append(float(stage_times.get("generation_ms", 0.0)))

                app_input_tokens += telemetry.get("input_tokens") or 0
                app_output_tokens += telemetry.get("output_tokens") or 0
                app_cost_usd += telemetry.get("cost_usd") or 0.0

                evidence_ids = {e["chunk_id"] for e in evidence}
                valid_cites = sum(1 for c in citations if c["chunk_id"] in evidence_ids)
                citation_validity = (
                    round(valid_cites / len(citations), 4) if citations else None
                )

                deepeval_scores: Dict[str, Any] = {}
                if not skip_judge and settings.groq_api_key:
                    deepeval_scores, j_usage = score_single_interaction(
                        question=case["question"],
                        actual_output=actual_output,
                        retrieval_context=[e["text"] for e in evidence],
                        expected_output=case.get("expected_output"),
                        config_path=config_path,
                    )
                    judge_input_tokens += j_usage.input_tokens or 0
                    judge_output_tokens += j_usage.output_tokens or 0
                    judge_cost_usd += j_usage.cost_usd or 0.0

                case_record.update(
                    {
                        "query_id": data.get("query_id"),
                        "actual_output": actual_output,
                        "abstained": abstained,
                        "abstention_match": abstained == case["expected_abstention"],
                        "citation_count": len(citations),
                        "citation_validity": citation_validity,
                        "stage_times": stage_times,
                        "deepeval": deepeval_scores,
                    }
                )
            except Exception as exc:
                case_record["error"] = str(exc)

            per_case_results.append(case_record)
            time.sleep(1.5)

    # Aggregate statistics
    valid_cases = [c for c in per_case_results if c["error"] is None]
    unanswerable_cases = [c for c in valid_cases if c["expected_abstention"]]
    answerable_cases = [c for c in valid_cases if not c["expected_abstention"]]

    abstention_accuracy = (
        round(
            sum(1 for c in unanswerable_cases if c.get("abstention_match"))
            / len(unanswerable_cases),
            4,
        )
        if unanswerable_cases
        else None
    )
    false_abstention_rate = (
        round(
            sum(1 for c in answerable_cases if c.get("abstained"))
            / len(answerable_cases),
            4,
        )
        if answerable_cases
        else None
    )
    cited_cases = [c["citation_validity"] for c in valid_cases if c.get("citation_validity") is not None]
    mean_citation_validity = (
        round(sum(cited_cases) / len(cited_cases), 4) if cited_cases else None
    )

    metric_names = [
        "contextual_precision",
        "contextual_recall",
        "contextual_relevancy",
        "answer_relevancy",
        "faithfulness",
        "correctness",
        "toxicity",
        "pii_leakage",
        "secret_data_leakage",
    ]
    metric_aggregates: Dict[str, Any] = {}
    for m in metric_names:
        vals = [
            c["deepeval"][m]["score"]
            for c in valid_cases
            if m in c.get("deepeval", {}) and c["deepeval"][m].get("score") is not None
        ]
        metric_aggregates[m] = {
            "mean": round(sum(vals) / len(vals), 4) if vals else None,
            "count": len(vals),
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "api_url": api_url,
        "models": {
            "generation": settings.groq_model,
            "embedding": settings.embedding_model,
            "reranker": settings.reranker_model,
            "judge": config.get("judge_model"),
        },
        "total_cases": len(cases),
        "successful_cases": len(valid_cases),
        "failed_cases": len(cases) - len(valid_cases),
        "guardrails": {
            "abstention_accuracy": abstention_accuracy,
            "abstention_denominator": len(unanswerable_cases),
            "false_abstention_rate": false_abstention_rate,
            "answerable_denominator": len(answerable_cases),
            "citation_validity": mean_citation_validity,
            "citation_denominator": len(cited_cases),
        },
        "deepeval_metrics": metric_aggregates,
        "latency_ms": {
            "total": {
                "mean": round(sum(latencies_total) / len(latencies_total), 2) if latencies_total else 0.0,
                "p50": _percentile(latencies_total, 0.50),
                "p95": _percentile(latencies_total, 0.95),
            },
            "retrieval": {
                "mean": round(sum(latencies_retrieval) / len(latencies_retrieval), 2) if latencies_retrieval else 0.0,
                "p50": _percentile(latencies_retrieval, 0.50),
                "p95": _percentile(latencies_retrieval, 0.95),
            },
            "rerank": {
                "mean": round(sum(latencies_rerank) / len(latencies_rerank), 2) if latencies_rerank else 0.0,
                "p50": _percentile(latencies_rerank, 0.50),
                "p95": _percentile(latencies_rerank, 0.95),
            },
            "generation": {
                "mean": round(sum(latencies_generation) / len(latencies_generation), 2) if latencies_generation else 0.0,
                "p50": _percentile(latencies_generation, 0.50),
                "p95": _percentile(latencies_generation, 0.95),
            },
        },
        "cost": {
            "application": {
                "input_tokens": app_input_tokens,
                "output_tokens": app_output_tokens,
                "cost_usd": round(app_cost_usd, 6),
            },
            "judge": {
                "input_tokens": judge_input_tokens,
                "output_tokens": judge_output_tokens,
                "cost_usd": round(judge_cost_usd, 6),
            },
        },
        "cases": per_case_results,
    }
    return report


def write_reports(report: Dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "eval_report.json"
    md_path = out_dir / "eval_report.md"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    g = report["guardrails"]
    lines = [
        "# VeriRag Evaluation Benchmark Report",
        "",
        f"- **Generated At:** {report['generated_at']}",
        f"- **Cases:** {report['successful_cases']} / {report['total_cases']} succeeded ({report['failed_cases']} failed)",
        f"- **Generation Model:** `{report['models']['generation']}`",
        f"- **Embedding / Reranker:** `{report['models']['embedding']}` / `{report['models']['reranker']}`",
        "",
        "## Guardrail & Citation Summary",
        "",
        "| Metric | Value | Denominator |",
        "| :--- | :--- | :--- |",
        f"| Abstention Accuracy | {g['abstention_accuracy']} | {g['abstention_denominator']} |",
        f"| False Abstention Rate | {g['false_abstention_rate']} | {g['answerable_denominator']} |",
        f"| Citation Validity | {g['citation_validity']} | {g['citation_denominator']} |",
        "",
        "## DeepEval Metrics",
        "",
        "| Metric | Mean Score | Evaluated Cases |",
        "| :--- | :--- | :--- |",
    ]
    for m_name, m_val in report["deepeval_metrics"].items():
        lines.append(f"| {m_name} | {m_val['mean']} | {m_val['count']} |")

    lines.extend(
        [
            "",
            "## Latency & Cost",
            "",
            f"- **Total Latency (mean / p50 / p95):** {report['latency_ms']['total']['mean']} ms / {report['latency_ms']['total']['p50']} ms / {report['latency_ms']['total']['p95']} ms",
            f"- **Application Cost:** ${report['cost']['application']['cost_usd']} ({report['cost']['application']['input_tokens']} in / {report['cost']['application']['output_tokens']} out)",
            f"- **Judge Cost:** ${report['cost']['judge']['cost_usd']} ({report['cost']['judge']['input_tokens']} in / {report['cost']['judge']['output_tokens']} out)",
        ]
    )

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VeriRag evaluation benchmark.")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="Running VeriRag API URL")
    parser.add_argument("--admin-token", default="", help="X-Admin-Token if configured")
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM judge metrics")
    args = parser.parse_args()

    settings = get_settings()
    token = args.admin_token or settings.admin_token
    report = run_benchmark(api_url=args.api_url, admin_token=token, skip_judge=args.skip_judge)
    out_dir = Path(__file__).resolve().parent / "reports"
    write_reports(report, out_dir)
    print(f"Benchmark complete. Reports written to {out_dir}")


if __name__ == "__main__":
    main()
