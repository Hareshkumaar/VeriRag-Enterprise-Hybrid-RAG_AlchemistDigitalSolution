"""FastAPI application, lifecycle reconciliation, LangGraph orchestration, SSE, and APIs."""

import json
import logging
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    UploadFile,
)
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import ABSTENTION_MESSAGE, get_settings
from backend.evaluator import score_single_interaction
from backend.generator import GroundedGenerator, ProviderUnavailableError
from backend.graph import GraphState, VeriRagGraphRunner
from backend.ingestion import IngestionError, compute_sha256, ingest_bytes
from backend.retriever import HybridRetriever
from backend.storage import StorageManager, utc_now_iso
from backend.telemetry import StageTimings, redact_secrets

settings = get_settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
logger = logging.getLogger("verirag")

# Single-process shared components
storage = StorageManager()
retriever = HybridRetriever(storage=storage)
generator = GroundedGenerator()
graph_runner = VeriRagGraphRunner(retriever=retriever, generator=generator)

# Benchmark job state
_benchmark_lock = threading.Lock()
_benchmark_state: Dict[str, Any] = {
    "status": "idle",
    "started_at": None,
    "finished_at": None,
    "error": None,
}


def _cleanup_stale_documents() -> None:
    """Retry cleanup for documents interrupted mid-indexing or mid-deletion."""
    for doc in storage.get_pending_cleanup_documents():
        doc_id = doc["document_id"]
        try:
            retriever.delete_document_vectors(doc_id)
        except Exception as exc:
            logger.warning("Cleanup vector delete failed for %s: %s", doc_id, exc)
        storage.delete_document_records(doc_id)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    with storage.mutation_lock:
        _cleanup_stale_documents()
        recon = retriever.reconcile_indexes()
        interrupted = storage.mark_interrupted_evaluations_on_startup()
        logger.info("Startup reconciliation: %s, interrupted_evals=%d", recon, interrupted)
    yield


app = FastAPI(title="VeriRag Enterprise Hybrid RAG", version="1.0.0", lifespan=lifespan)


@app.exception_handler(IngestionError)
async def ingestion_error_handler(_request, exc: IngestionError):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.exception_handler(ProviderUnavailableError)
async def provider_error_handler(_request, exc: ProviderUnavailableError):
    return JSONResponse(status_code=503, content={"detail": redact_secrets(str(exc))})


def require_admin(x_admin_token: Optional[str] = Header(default=None)) -> None:
    """Protect mutation, audit, and evaluation endpoints when ADMIN_TOKEN is configured."""
    configured = settings.admin_token.strip()
    if configured and x_admin_token != configured:
        raise HTTPException(status_code=401, detail="Invalid or missing X-Admin-Token.")


# --- Request/Response Schemas ---


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    document_ids: Optional[List[str]] = None
    department: Optional[str] = None


class EvaluateRequest(BaseModel):
    expected_output: Optional[str] = None
    expected_context: Optional[List[str]] = None


class BenchmarkRunRequest(BaseModel):
    skip_judge: bool = False


# --- Background Live Evaluation & Benchmark ---


def _run_live_evaluation(
    query_id: str,
    question: str,
    answer: str,
    retrieval_context: List[str],
    expected_output: Optional[str] = None,
    expected_context: Optional[List[str]] = None,
) -> None:
    try:
        scores, judge_usage = score_single_interaction(
            question=question,
            actual_output=answer,
            retrieval_context=retrieval_context,
            expected_output=expected_output,
            expected_context=expected_context,
        )
        storage.upsert_evaluation_result(
            query_id=query_id,
            status="completed",
            scores=scores,
            judge_input_tokens=judge_usage.input_tokens,
            judge_output_tokens=judge_usage.output_tokens,
            judge_cost_usd=judge_usage.cost_usd,
            error_message=None,
        )
    except Exception as exc:
        storage.upsert_evaluation_result(
            query_id=query_id,
            status="error",
            scores={},
            error_message=str(exc),
        )


def _run_benchmark_job(api_url: str, admin_token: str, skip_judge: bool) -> None:
    from evals.evaluate_rag import run_benchmark, write_reports

    try:
        report = run_benchmark(api_url=api_url, admin_token=admin_token, skip_judge=skip_judge)
        out_dir = Path(__file__).resolve().parent.parent / "evals" / "reports"
        write_reports(report, out_dir)
        with _benchmark_lock:
            _benchmark_state["status"] = "completed"
            _benchmark_state["finished_at"] = utc_now_iso()
            _benchmark_state["error"] = None
    except Exception as exc:
        with _benchmark_lock:
            _benchmark_state["status"] = "error"
            _benchmark_state["finished_at"] = utc_now_iso()
            _benchmark_state["error"] = redact_secrets(str(exc))


# --- Helpers ---


def _finalize_chat_payload(
    query_id: str,
    req: ChatRequest,
    state: GraphState,
    background_tasks: Optional[BackgroundTasks] = None,
) -> Dict[str, Any]:
    gen_result = state["final_result"]
    retrieved = state.get("selected_evidence", [])
    timings: StageTimings = state["timings"]
    outcome = "abstained" if gen_result.abstained else "answered"

    citations_payload = [
        {
            "chunk_id": c.chunk_id,
            "label": c.label,
            "document_id": c.document_id,
            "document_name": c.document_name,
            "department": c.department,
            "section_heading": c.section_heading,
            "page_number": c.page_number,
            "source_locator": c.source_locator,
            "text": c.text,
        }
        for c in gen_result.citations
    ]

    evidence_payload = [
        {
            "chunk_id": ch.chunk_id,
            "document_id": ch.document_id,
            "document_name": ch.document_name,
            "department": ch.department,
            "section_heading": ch.section_heading,
            "page_number": ch.page_number,
            "source_locator": ch.source_locator,
            "text": ch.text,
            "flagged_injection": ch.flagged_injection,
            "dense_rank": ch.dense_rank,
            "dense_similarity": ch.dense_similarity,
            "sparse_rank": ch.sparse_rank,
            "sparse_score": ch.sparse_score,
            "rrf_score": ch.rrf_score,
            "reranker_score": ch.reranker_score,
        }
        for ch in retrieved
    ]

    filters = {"document_ids": req.document_ids, "department": req.department}
    stage_events = state.get("stage_events", [])
    verification_reasons = state.get("verification_reasons", [])
    attempt_count = state.get("attempt_count", 1)

    storage.insert_audit(
        query_id=query_id,
        question=req.question,
        filters=filters,
        outcome=outcome,
        abstention_reason=gen_result.abstention_reason,
        answer=gen_result.answer,
        cited_chunks=citations_payload,
        stage_times=timings.to_dict(),
        input_tokens=gen_result.usage.input_tokens,
        output_tokens=gen_result.usage.output_tokens,
        cost_usd=gen_result.usage.cost_usd,
        usage_estimated=gen_result.usage.estimated,
        model_used=gen_result.model_used,
        attempt_count=attempt_count,
        stage_events=stage_events,
        verification_reasons=verification_reasons,
    )

    eval_status = "skipped"
    with _benchmark_lock:
        bench_running = _benchmark_state["status"] == "running"
    if settings.auto_live_eval and settings.groq_api_key and not bench_running:
        eval_status = "pending"
        storage.upsert_evaluation_result(query_id=query_id, status="pending", scores={})
        if background_tasks is not None:
            background_tasks.add_task(
                _run_live_evaluation,
                query_id,
                req.question,
                gen_result.answer,
                [c.text for c in retrieved],
            )
        else:
            threading.Thread(
                target=_run_live_evaluation,
                args=(query_id, req.question, gen_result.answer, [c.text for c in retrieved]),
                daemon=True,
            ).start()

    return {
        "query_id": query_id,
        "answer": gen_result.answer,
        "abstained": gen_result.abstained,
        "abstention_reason": gen_result.abstention_reason,
        "citations": citations_payload,
        "evidence": evidence_payload,
        "telemetry": {
            "stage_times": timings.to_dict(),
            "input_tokens": gen_result.usage.input_tokens,
            "output_tokens": gen_result.usage.output_tokens,
            "cost_usd": gen_result.usage.cost_usd,
            "usage_estimated": gen_result.usage.estimated,
            "pricing_date": gen_result.usage.pricing_date,
            "model_used": gen_result.model_used,
            "attempt_count": attempt_count,
            "stage_events": stage_events,
            "verification_reasons": verification_reasons,
            "refined_query": state.get("refined_query"),
        },
        "evaluation_status": eval_status,
    }


# --- Endpoints ---


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    docs = storage.list_documents()
    ready_docs = [d for d in docs if d["status"] == "ready"]
    ready_chunks = sum(d["chunk_count"] for d in ready_docs)
    return {
        "status": "ok",
        "ready_documents": len(ready_docs),
        "ready_chunks": ready_chunks,
        "models": {
            "generation_primary": settings.groq_model,
            "generation_fallback": settings.gemini_model if settings.gemini_api_key else None,
            "embedding": settings.embedding_model,
            "reranker": settings.reranker_model,
        },
        "auto_live_eval": settings.auto_live_eval,
        "admin_protected": bool(settings.admin_token.strip()),
    }


@app.post("/api/documents", dependencies=[Depends(require_admin)])
async def upload_document(
    file: UploadFile = File(...),
    department: str = Form("General"),
) -> Dict[str, Any]:
    dept = department.strip() or "General"
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    chunks_buf: List[bytes] = []
    total_read = 0
    max_bytes = settings.max_upload_bytes
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"File exceeds maximum size of {settings.max_upload_mb} MB.",
            )
        chunks_buf.append(chunk)

    data = b"".join(chunks_buf)
    file_hash = compute_sha256(data)

    with storage.mutation_lock:
        existing = storage.find_document_by_hash(file_hash)
        if existing:
            return {
                "document_id": existing["document_id"],
                "document_name": existing["document_name"],
                "department": existing["department"],
                "status": existing["status"],
                "chunk_count": existing["chunk_count"],
                "duplicate": True,
                "message": "Document with identical content already indexed.",
            }

        doc_id = f"doc_{uuid.uuid4().hex[:12]}"
        uploaded_at = utc_now_iso()
        ext = Path(filename).suffix.lower()

        storage.create_document_indexing(
            document_id=doc_id,
            document_name=filename,
            department=dept,
            file_hash=file_hash,
            file_ext=ext,
            file_size_bytes=len(data),
            uploaded_at=uploaded_at,
        )

        try:
            _, chunk_dicts = ingest_bytes(
                document_id=doc_id,
                filename=filename,
                department=dept,
                data=data,
                uploaded_at=uploaded_at,
                embed_fn=retriever.embed_texts,
            )
            storage.insert_chunks(chunk_dicts)
            retriever.upsert_chunks(chunk_dicts)
            storage.mark_document_ready(doc_id, len(chunk_dicts))
            retriever.rebuild_bm25()
        except IngestionError as exc:
            storage.mark_document_failed(doc_id, exc.message)
            raise
        except Exception as exc:
            try:
                retriever.delete_document_vectors(doc_id)
            except Exception:
                pass
            storage.mark_document_failed(doc_id, str(exc))
            raise HTTPException(status_code=500, detail="Document indexing failed.") from exc

        return {
            "document_id": doc_id,
            "document_name": filename,
            "department": dept,
            "status": "ready",
            "chunk_count": len(chunk_dicts),
            "duplicate": False,
        }


@app.get("/api/documents")
def list_documents(department: Optional[str] = Query(default=None)) -> Dict[str, Any]:
    docs = storage.list_documents(department=department)
    return {"documents": docs}


@app.delete("/api/documents/{document_id}", dependencies=[Depends(require_admin)])
def delete_document(document_id: str) -> Dict[str, Any]:
    with storage.mutation_lock:
        doc = storage.get_document(document_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")

        storage.mark_document_deleting(document_id)
        try:
            retriever.delete_document_vectors(document_id)
        except Exception as exc:
            logger.error("Failed to delete Chroma vectors for %s: %s", document_id, exc)
            raise HTTPException(status_code=500, detail="Vector cleanup failed.") from exc

        storage.delete_document_records(document_id)
        retriever.rebuild_bm25()
        return {"deleted": True, "document_id": document_id}


@app.get("/api/chunks/{chunk_id}")
def get_chunk(chunk_id: str) -> Dict[str, Any]:
    chunk = storage.get_chunk(chunk_id)
    if not chunk:
        raise HTTPException(status_code=404, detail="Chunk not found or document removed.")
    return {
        "chunk_id": chunk["chunk_id"],
        "document_id": chunk["document_id"],
        "document_name": chunk["document_name"],
        "department": chunk["department"],
        "section_heading": chunk["section_heading"],
        "page_number": chunk["page_number"],
        "source_locator": chunk["source_locator"],
        "text": chunk["text"],
        "flagged_injection": bool(chunk["flagged_injection"]),
    }


@app.post("/api/chat")
def chat_query(req: ChatRequest, background_tasks: BackgroundTasks) -> Dict[str, Any]:
    query_id = f"q_{uuid.uuid4().hex[:12]}"
    t_start = time.perf_counter()

    try:
        state = graph_runner.run(
            question=req.question,
            document_ids=req.document_ids,
            department=req.department,
        )
    except ProviderUnavailableError as exc:
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        storage.insert_audit(
            query_id=query_id,
            question=req.question,
            filters={"document_ids": req.document_ids, "department": req.department},
            outcome="error",
            abstention_reason=None,
            answer="",
            cited_chunks=[],
            stage_times={"total_ms": total_ms},
            input_tokens=None,
            output_tokens=None,
            cost_usd=None,
            usage_estimated=False,
            model_used=None,
            error_message=str(exc),
        )
        raise

    return _finalize_chat_payload(query_id, req, state, background_tasks)


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """Stream real LangGraph pipeline stage events over SSE; emit verified answer only at finalize."""
    query_id = f"q_{uuid.uuid4().hex[:12]}"
    ev_queue: queue.Queue = queue.Queue()

    def _worker() -> None:
        t_start = time.perf_counter()
        try:
            state = graph_runner.run(
                question=req.question,
                document_ids=req.document_ids,
                department=req.department,
                on_event=lambda e: ev_queue.put(("stage", e)),
            )
            payload = _finalize_chat_payload(query_id, req, state, background_tasks=None)
            ev_queue.put(("final", payload))
        except ProviderUnavailableError as exc:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            storage.insert_audit(
                query_id=query_id,
                question=req.question,
                filters={"document_ids": req.document_ids, "department": req.department},
                outcome="error",
                abstention_reason=None,
                answer="",
                cited_chunks=[],
                stage_times={"total_ms": total_ms},
                input_tokens=None,
                output_tokens=None,
                cost_usd=None,
                usage_estimated=False,
                model_used=None,
                error_message=str(exc),
            )
            ev_queue.put(("error", {"detail": redact_secrets(str(exc)), "status_code": 503}))
        except Exception as exc:
            ev_queue.put(("error", {"detail": redact_secrets(str(exc)), "status_code": 500}))
        finally:
            ev_queue.put(("done", None))

    threading.Thread(target=_worker, daemon=True).start()

    def _sse_gen() -> Iterator[str]:
        while True:
            kind, data = ev_queue.get()
            if kind == "done":
                break
            yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"

    return StreamingResponse(_sse_gen(), media_type="text/event-stream")


@app.get("/api/audit", dependencies=[Depends(require_admin)])
def get_audit(
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> Dict[str, Any]:
    data = storage.list_audit_records(limit=limit, offset=offset)
    for item in data["items"]:
        eval_res = storage.get_evaluation_result(item["query_id"])
        item["evaluation"] = eval_res
    return data


@app.get("/api/metrics", dependencies=[Depends(require_admin)])
def get_metrics() -> Dict[str, Any]:
    live_metrics = storage.get_aggregate_metrics()
    report_path = Path(__file__).resolve().parent.parent / "evals" / "reports" / "eval_report.json"
    latest_benchmark = None
    if report_path.exists():
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                latest_benchmark = json.load(f)
        except Exception:
            latest_benchmark = None
    return {
        "live": live_metrics,
        "latest_benchmark": latest_benchmark,
    }


@app.post("/api/evaluate/{query_id}", dependencies=[Depends(require_admin)])
def evaluate_query(
    query_id: str,
    req: Optional[EvaluateRequest] = None,
) -> Dict[str, Any]:
    record = storage.get_audit_record(query_id)
    if not record:
        raise HTTPException(status_code=404, detail="Audit record not found.")

    context_texts = [c.get("text", "") for c in record.get("cited_chunks", []) if c.get("text")]
    storage.upsert_evaluation_result(query_id=query_id, status="pending", scores={})

    _run_live_evaluation(
        query_id=query_id,
        question=record["question"],
        answer=record["answer"] or ABSTENTION_MESSAGE,
        retrieval_context=context_texts,
        expected_output=req.expected_output if req else None,
        expected_context=req.expected_context if req else None,
    )
    return storage.get_evaluation_result(query_id) or {"query_id": query_id, "status": "error"}


@app.post("/api/benchmark/run", dependencies=[Depends(require_admin)])
def start_benchmark(
    req: Optional[BenchmarkRunRequest] = None,
    x_admin_token: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    with _benchmark_lock:
        if _benchmark_state["status"] == "running":
            return dict(_benchmark_state)
        _benchmark_state["status"] = "running"
        _benchmark_state["started_at"] = utc_now_iso()
        _benchmark_state["finished_at"] = None
        _benchmark_state["error"] = None

    skip_judge = req.skip_judge if req else False
    token = x_admin_token or settings.admin_token
    threading.Thread(
        target=_run_benchmark_job,
        args=("http://127.0.0.1:8000", token, skip_judge),
        daemon=True,
    ).start()
    return dict(_benchmark_state)


@app.get("/api/benchmark/status", dependencies=[Depends(require_admin)])
def get_benchmark_status() -> Dict[str, Any]:
    report_path = Path(__file__).resolve().parent.parent / "evals" / "reports" / "eval_report.json"
    latest_report = None
    if report_path.exists():
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                latest_report = json.load(f)
        except Exception:
            latest_report = None
    with _benchmark_lock:
        state = dict(_benchmark_state)
    state["latest_report"] = latest_report
    return state


# --- Static React SPA Serving (Production) ---
_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    assets_dir = _FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found.")
        candidate = _FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_FRONTEND_DIST / "index.html"))
