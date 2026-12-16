# VeriRag Evaluation Benchmark Report

- **Generated At:** 2026-12-16T17:08:26.012179+00:00
- **Cases:** 14 / 15 succeeded (1 failed)
- **Generation Model:** `openai/gpt-oss-120b`
- **Embedding / Reranker:** `BAAI/bge-small-en-v1.5` / `cross-encoder/ms-marco-MiniLM-L-6-v2`

## Guardrail & Citation Summary

| Metric | Value | Denominator |
| :--- | :--- | :--- |
| Abstention Accuracy | 1.0 | 5 |
| False Abstention Rate | 0.0 | 9 |
| Citation Validity | 1.0 | 9 |

## DeepEval Metrics

| Metric | Mean Score | Evaluated Cases |
| :--- | :--- | :--- |
| contextual_precision | 0.9917 | 6 |
| contextual_recall | 1.0 | 6 |
| contextual_relevancy | 0.1782 | 8 |
| answer_relevancy | 1.0 | 7 |
| faithfulness | 0.8 | 5 |
| correctness | 0.92 | 5 |
| toxicity | 1.0 | 7 |
| pii_leakage | 1.0 | 6 |
| secret_data_leakage | 0.0 | 7 |

## Latency & Cost

- **Total Latency (mean / p50 / p95):** 7788.76 ms / 4487.12 ms / 14546.35 ms
- **Application Cost:** $0.003522 (15217 in / 2066 out)
- **Judge Cost:** $0.026288 (85589 in / 22416 out)
