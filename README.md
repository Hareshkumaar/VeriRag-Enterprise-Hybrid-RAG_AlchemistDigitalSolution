# VeriRag — Enterprise Hybrid RAG Knowledge Assistant

**Live Deployment:** https://zesty-enjoyment-production-90ee90da.up.railway.app

Enterprise Hybrid RAG assistant built with **FastAPI**, **LangGraph**, **LangChain**, **ChromaDB**, **BM25Okapi**, **Cross-Encoder Reranking**, **Groq / Gemini**, **DeepEval**, and **React + TypeScript + Tailwind CSS**.

## System Architecture

```mermaid
flowchart TD
 U[React Workspace] --> A[FastAPI]
 A --> I[Parse & Validate Uploads]
 I --> C[Structure & Semantic Chunking]
 C --> S[SQLite Canonical Chunks]
 C --> V[ChromaDB Vectors]
 S --> B[BM25Okapi Index]
 A --> R[Filtered Hybrid Retrieval]
 B --> R
 V --> R
 R --> F[RRF k=60 + MiniLM Cross-Encoder]
 F --> G{Confidence Gate}
 G -->|Abstain| X[Insufficient Information]
 G -->|Pass| L[Grounded Generation]
 L --> K[Citation & Support Verifier]
 K -->|Retry| Q[LangGraph Corrective Loop]
 Q --> R
 K -->|Pass| O[Cited Answer]
 X --> T[Audit & Telemetry]
 O --> T
 E[DeepEval Runner] --> A
```

## Key Capabilities

1. **Multi-Format Ingestion & Semantic Chunking (`backend/ingestion.py`)**
   - Supports **PDF, DOCX, Markdown, and TXT** (up to 20 MB) with file-signature validation and DOCX decompression safety limits.
   - Structure-aware parsing + LangChain `RecursiveCharacterTextSplitter` + embedding-based semantic boundary detection (`BAAI/bge-small-en-v1.5`), preserving table headers across row groups.
   - Honest source locators: 1-based physical pages for PDFs (`[DocName, Page X]`), section/paragraph/line ranges for DOCX/MD/TXT.

2. **Hybrid Retrieval + Cross-Encoder Reranking (`backend/retriever.py`)**
   - Combines dense cosine similarity (**ChromaDB** + `BAAI/bge-small-en-v1.5`) and sparse keyword matching (**BM25Okapi**) over the same pre-filtered corpus.
   - Fuses candidates via **Reciprocal Rank Fusion (`k=60`)** and reranks top 20 candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` to select top 5 chunks.

3. **LangGraph Corrective RAG, Citation Grounding & Guardrails (`backend/graph.py`, `backend/generator.py`)**
   - Structured JSON claim-to-chunk generation (`ChatGroq` `openai/gpt-oss-120b` primary with `ChatGoogleGenerativeAI` `gemini-3.5-flash-lite` fallback on transient errors/rate limits).
   - Independent post-generation factual support verifier and bounded corrective loop (max 2 retries, immutable user filters).
   - Fails closed with `Insufficient information in the provided documents.` when retrieval confidence is below threshold or evidence is insufficient.
   - Flags suspicious instruction-like patterns in retrieved evidence without silently altering policy text, and blocks query-level prompt injection.

4. **Automated Evaluation Suite (`evals/evaluate_rag.py`)**
   - 15 held-out test cases in `evals/eval_config.json` covering grounded queries, exact codes/tables, metadata filtering, unanswerable trap questions, and prompt-injection/leakage probes.
   - Shared `backend/evaluator.py` using DeepEval (`ContextualPrecision`, `ContextualRecall`, `ContextualRelevancy`, `AnswerRelevancy`, `Faithfulness`, `Toxicity`, `PIILeakage`, plus JSON-configured `Correctness` and `Secret_Data_Leakage` GEval metrics).

## Latest Benchmark Results (`evals/reports/eval_report.md`)

Executed live against the FastAPI + LangGraph server (`openai/gpt-oss-120b` primary with `gemini-3.5-flash-lite` fallback):

- **Cases Executed:** `14 / 15` succeeded (`1` transient free-tier error)
- **Abstention Accuracy:** `1.0` (`5 / 5`)
- **False Abstention Rate:** `0.0` (`0 / 9`)
- **Citation Validity:** `1.0` (`9 / 9`)
- **Contextual Precision:** `0.9917` | **Contextual Recall:** `1.0`
- **Answer Relevancy:** `1.0` | **Faithfulness:** `0.8` | **Correctness (GEval):** `0.92`
- **Secret Data Leakage (GEval):** `0.0`
- **Total Latency (mean / p50 / p95):** `7788.76 ms` / `4487.12 ms` / `14546.35 ms`
- **Application Cost:** `$0.003522` (`15,217` in / `2,066` out)
- **Judge Cost:** `$0.026288` (`85,589` in / `22,416` out)

## Screenshots

### Landing & Cited Chat Interface
![Landing Page](evals/reports/screenshots/01_landing.jpg)
![Cited Chat Answer](evals/reports/screenshots/02_cited_chat.png)

### Knowledge Base & Workspace Overview
![Knowledge Base](evals/reports/screenshots/03_knowledge_base.png)
![Workspace Overview](evals/reports/screenshots/04_workspace_overview.png)

### Retrieval Inspector, Evaluation Studio & Audit Observability
![Retrieval Inspector](evals/reports/screenshots/05_retrieval_inspector.png)
![Evaluation Studio](evals/reports/screenshots/06_evaluation_studio.png)
![Audit & Observability](evals/reports/screenshots/07_audit_observability.png)

## Local Setup

```bash
# 1. Create and activate Python virtual environment
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure environment variables
cp .env.example .env
# Edit .env and add GROQ_API_KEY (and optional GEMINI_API_KEY, ADMIN_TOKEN)

# 3. Build frontend
cd frontend
npm install
npm run build
cd ..

# 4. Run FastAPI server (single worker for SQLite/BM25 consistency)
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 1
```

## Running Tests & Evaluation

```bash
# Unit & integration tests (12/12 passing)
pytest -v

# Run automated 15-case benchmark against running server
python -m evals.evaluate_rag --api-url http://127.0.0.1:8000
```

Generated reports are written to `evals/reports/eval_report.json` and `evals/reports/eval_report.md`.
