# VeriRag — Project Overview & Solution Architecture

**Repository / Folder Name:** `VeriRag-Enterprise-Hybrid-RAG_AlchemistDigitalSolution`  
**Target Deadline:** December 16, 2026, 11:59 PM (PKT)  
**Baseline Reviewed:** Existing `ai_assistant` project (`/home/haresh/Downloads/ai_voice_agent.2/ai_assistant`) — kept untouched; VeriRag is built as a dedicated standalone project in `Downloads/`.

---

## 1. Existing Project Review (`ai_assistant` Baseline)

Before designing VeriRag, the existing `ai_assistant` codebase was reviewed across backend, RAG, frontend, and tests:

| Area | What Exists in `ai_assistant` | Strengths to Reuse | Gaps vs. VeriRag Task 4 |
| :--- | :--- | :--- | :--- |
| **Backend & API** | `FastAPI` (`backend/main.py`, 725 lines), SSE streaming, health & auth routes | Clean FastAPI structure, rate-limit handling, `.env.example`, Vercel-ready setup | Needs dedicated document library metadata endpoints, audit log API, and token/cost/latency telemetry |
| **Ingestion & Chunking** | `backend/rag_service.py` (668 lines): `PDF`, `TXT`, `MD`, `CSV`, `JSON`; `chunk_text(1000, 120)` | Solid boundary-aware splitting (`\n` / space) and per-file scoping (`filenames`) | Missing **DOCX**, `20MB` upload limit, **`page_number`**, **`section_heading`**, **`department`** metadata, and `/sample_docs` |
| **Retrieval & Reranking** | `BAAI/bge-small-en-v1.5` + `FAISS` (local) / HF Router cosine (Vercel); `_lexical_rank_chunks` fallback | Fast semantic search & lexical fallback exist independently | Missing true **BM25 + Dense Vector Reciprocal Rank Fusion (RRF)**, **ChromaDB / Qdrant**, and **Cross-Encoder reranking** (`ms-marco-MiniLM`) |
| **Guardrails & Synthesis** | `backend/agent.py` (1,258 lines): LangGraph Self-RAG (`grade_docs` → `generate_rag` → `grade_answer` → `rag_fallback`) + `[UNTRUSTED_EXTERNAL_DATA]` framing | Strong Self-RAG verification loop, honest abstention, multi-provider LLM failover (Groq + Gemini) | Missing structured inline **`[DocName, Page X]`** citations mapped to clickable UI passages, numeric confidence abstention wording, and active injection sanitization |
| **Frontend UI** | `frontend/` (`chat.html`, `js/chat.js`, Tailwind) | Clean chat interface with file upload/list/delete | Missing **"Retrieved Evidence & Relevance Scores"** expandable drawer, clickable citations, and **Token / Cost / Latency / Audit Log** panel |
| **Evaluation Suite** | `tests/test_whole_app.py` (1,086 lines, 18 unit tests) | Good unit/integration test discipline | Missing **`evaluate_rag.py`** using **DeepEval** (Retriever + Generator metrics, JSON `Correctness` GEval with CoT & Rubric, Cost & Latency tracking, 15+ Q&A trap suite) |

---

## 2. Problem Statement

Standard RAG chatbots fail in enterprise settings due to four core issues:
1. **Weak Retrieval:** Pure dense vector search misses exact acronyms, error codes, and policy numbers, while splitting chunks mid-table or mid-heading loses context.
2. **No Relevance Reranking:** Top-K vector hits often include noisy chunks that dilute the LLM prompt.
3. **Hallucinations & Missing Traceability:** LLMs invent unsupported facts when context is thin, omit page-level citations, or fall victim to indirect prompt injections hidden inside uploaded PDFs.
4. **No Production Observability or Eval:** Teams lack automated measurement of retrieval precision/recall, faithfulness, toxicity, data leakage, correctness, token cost, and latency.

---

## 3. Proposed Solution: VeriRag

**VeriRag** is a production-grade **Enterprise Hybrid RAG Knowledge Assistant** built with **FastAPI**, **ChromaDB / Qdrant**, **BM25 + Dense RRF**, **Cross-Encoder Reranking**, a **Clean Web Dashboard (React / Streamlit)**, and a **DeepEval Evaluation Suite**.

```mermaid
flowchart TB
    subgraph Ingestion["1. Multi-Format Ingestion & Chunking"]
        D["PDF / DOCX / MD / TXT (<= 20MB)"] --> P["Parser + Injection Sanitizer<br/>(doc_name, page, section_heading, dept, uploaded_at)"]
        P --> CH["Structure-Aware Semantic/Recursive Chunker"]
        CH --> VS["Vector Store (ChromaDB / Qdrant)"]
        CH --> BM["Sparse Index (BM25)"]
    end

    subgraph Retrieval["2. Hybrid Retrieval + Reranking"]
        Q["Sanitized User Query + Metadata Filters"] --> BM & VS
        BM & VS --> RRF["Reciprocal Rank Fusion (RRF)"]
        RRF --> CE["Cross-Encoder Reranker<br/>(ms-marco-MiniLM-L-6-v2)"]
        CE --> TH{"Confidence >= Threshold?"}
    end

    subgraph Guardrails["3. Grounded Generation & Guardrails"]
        TH -- "No" --> ABS["Abstention Response:<br/>'Insufficient information in the provided documents'"]
        TH -- "Yes" --> LLM["Grounded LLM (Groq / Gemini)<br/>Inline [DocName, Page X] Citations"]
        LLM --> TEL["Telemetry Logger<br/>(Tokens, Cost $, Retrieval/Gen Latency, Audit Log)"]
    end

    subgraph Eval["4. DeepEval Suite (evals/evaluate_rag.py)"]
        JSON["eval_config.json<br/>(15+ Q&A + Correctness GEval CoT & Rubric)"] --> EV["Retriever + Generator + Cost/Latency Evaluator"]
    end
```

---

## 4. Key Capabilities & Evaluation Coverage

1. **Multi-Format Enterprise Ingestion (`/sample_docs` + Upload):**
   - Supports `PDF`, `DOCX`, `Markdown`, and `TXT` (up to `20MB` per file) with rich metadata (`document_name`, `page_number`, `section_heading`, `department`, `uploaded_at`).
   - Ships with `/sample_docs` containing 4 realistic enterprise SOPs (`IT_Security_Policy.pdf`, `HR_Leave_Remote_Work_SOP.docx`, `Vendor_Procurement_Guidelines.md`, `API_Integration_Handbook.txt`).

2. **Hybrid Retrieval (BM25 + Dense Vector RRF) & Cross-Encoder Reranking:**
   - Combines sparse BM25 keyword matching with dense `BAAI/bge-small-en-v1.5` vector similarity via **Reciprocal Rank Fusion (RRF)**.
   - Reranks top candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` before answer generation, with document & department metadata filtering.

3. **Citation Grounding, Injection Defense & Abstention:**
   - Enforces structured inline citations (`[DocName, Page 4]`) linked to clickable source snippets in the UI.
   - Sanitizes document text and user queries against indirect prompt injection patterns, wraps context as untrusted data, and enforces confidence-threshold abstention (`"Insufficient information in the provided documents"`).

4. **Interactive Knowledge Workspace & Telemetry:**
   - Document Library Manager (upload, status, chunk count, delete).
   - Cited Chat UI with expandable **"Retrieved Evidence & Relevance Scores"** drawer.
   - Live **Token Usage, Estimated Cost ($), Retrieval/Generation Latency (ms), and Query Audit Log**.

5. **DeepEval Application Evaluation Suite (`evaluate_rag.py` + `eval_config.json`):**
   - **Built-in DeepEval Retriever Metrics:** `ContextualPrecisionMetric`, `ContextualRecallMetric`, `ContextualRelevancyMetric`.
   - **Built-in DeepEval Generator Metrics:** `AnswerRelevancyMetric`, `FaithfulnessMetric`, `ToxicityMetric`, `PIILeakageMetric`.
   - **JSON-Configured `GEval` Metrics:** `Correctness` (with 5 CoT steps + 5-band Rubric) and `Secret_Data_Leakage` (system prompt / API key leak guard).
   - **Task 4 & Operational Metrics:** `Citation Accuracy`, `Abstention Accuracy`, `Latency (p50/p95 ms)`, and `Token Usage & Cost ($ USD)`.
