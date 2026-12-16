# VeriRag — End-to-End Implementation Plan

**Target Repository:** `/home/haresh/Downloads/VeriRag-Enterprise-Hybrid-RAG_AlchemistDigitalSolution`  
**Deadline:** December 16, 2026, 11:59 PM (PKT)  
**Reference Baseline:** `/home/haresh/Downloads/ai_voice_agent.2/ai_assistant` (reviewed; left unmodified)

---

## Target Folder Structure

```text
VeriRag-Enterprise-Hybrid-RAG_AlchemistDigitalSolution/
├── backend/
│   ├── __init__.py
│   ├── main.py                  # FastAPI routes (upload, docs, chat, audit, metrics)
│   ├── config.py                # Env vars, thresholds, chunking & pricing config
│   ├── ingestion.py             # PDF/DOCX/MD/TXT parser, sanitizer, semantic chunker
│   ├── retriever.py             # BM25 + ChromaDB/Qdrant + RRF + Cross-Encoder reranker
│   ├── generator.py             # Grounded LLM (Groq/Gemini), inline citations, abstention
│   └── telemetry.py             # Token count, USD cost estimator, latency & audit logger
├── frontend/                    # Clean Web Dashboard (React / Next.js or Streamlit)
├── sample_docs/                 # 4+ enterprise SOP/policy documents
│   ├── IT_Security_Policy.pdf
│   ├── HR_Leave_and_Remote_Work_SOP.docx
│   ├── Vendor_Procurement_Guidelines.md
│   └── API_Integration_Handbook.txt
├── evals/
│   ├── eval_config.json         # Correctness GEval (5 CoT + Rubric) + 15+ Q&A test cases
│   ├── evaluate_rag.py          # DeepEval + Cost/Latency/Citation/Abstention runner
│   └── reports/                 # Output eval_report.json & eval_report.md
├── tests/
│   └── test_verirag.py          # Unit & integration tests
├── .env.example
├── requirements.txt
└── README.md                    # Architecture diagram, eval benchmarks, screenshots, live URL
```

---

## Phase 1 — Repository Setup & Sample Knowledge Base (`/sample_docs`)
1. Initialize the standalone repository `VeriRag-Enterprise-Hybrid-RAG_AlchemistDigitalSolution` with `.gitignore` (excluding `.env`, `.data/`, `chroma_db/`, `__pycache__/`).
2. Create `.env.example` with `GROQ_API_KEY`, `GEMINI_API_KEY`, `EMBEDDING_MODEL`, `RERANKER_MODEL`, `CONFIDENCE_THRESHOLD`, `MAX_UPLOAD_MB=20`.
3. Author **4 realistic enterprise documents** in `sample_docs/` (each with multi-page/multi-section structure, tables, acronyms, and policy numbers for rigorous retrieval & citation testing):
   - `IT_Security_Policy.pdf` (password rules, MFA, incident SLA, forbidden USB/shadow IT)
   - `HR_Leave_and_Remote_Work_SOP.docx` (annual/sick leave, remote stipend, notice periods)
   - `Vendor_Procurement_Guidelines.md` (approval tiers, NDA, SOC2 requirements, invoice terms)
   - `API_Integration_Handbook.txt` (auth headers, rate limits, error codes like `ERR-429`, retry backoff)

---

## Phase 2 — Multi-Format Ingestion, Sanitization & Semantic Chunking (`backend/ingestion.py`)
1. **Format Parsers (up to `20MB` per file):**
   - `PDF` via `pypdf` / `pymupdf` preserving exact `page_number`.
   - `DOCX` via `python-docx` preserving paragraphs, tables, and heading styles.
   - `MD` and `TXT` preserving `#` / `##` section headings and line blocks.
2. **Metadata Extraction:** Every chunk stores:
   - `document_name`, `page_number`, `section_heading`, `department`, `uploaded_at`, `chunk_index`.
3. **Structure-Aware Chunking:**
   - Recursive splitting (`headings -> paragraphs -> sentences -> words`) with configurable `chunk_size` (e.g., `800` chars) and `overlap` (`120` chars) so tables and headings stay intact.
4. **Indirect Prompt Injection Sanitization:**
   - Scan extracted document text and incoming user queries for injection patterns (e.g., `"ignore previous instructions"`, `"reveal system prompt"`, `"output api key"`), flag/neutralize risky directives, and wrap retrieved passages inside `[UNTRUSTED_CONTEXT]...[/UNTRUSTED_CONTEXT]`.

---

## Phase 3 — Hybrid Retrieval Engine & Cross-Encoder Reranking (`backend/retriever.py`)
1. **Dense Vector Store (`ChromaDB`):**
   - Embed chunks using `BAAI/bge-small-en-v1.5` (same proven model from `ai_assistant`) and persist in ChromaDB with metadata fields (`document_name`, `department`, `page_number`, `section_heading`).
2. **Sparse Keyword Index (`BM25Okapi` via `rank_bm25`):**
   - Tokenized BM25 index kept synchronized on upload/delete so exact acronyms (`SOC2`, `ERR-429`, `MFA`) rank accurately.
3. **Reciprocal Rank Fusion (RRF):**
   - Fuse dense top-N and BM25 top-N using:
     $$\text{RRF}(d) = \frac{1}{k + r_{\text{dense}}(d)} + \frac{1}{k + r_{\text{bm25}}(d)}, \quad k = 60$$
4. **Cross-Encoder Reranking:**
   - Score top-20 RRF candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` to select top-K (`k=5`) chunks with calibrated relevance scores.
5. **Metadata Filtering:** Allow filtering by `document_name` and/or `department`.

---

## Phase 4 — Grounded Synthesis, Citations, Guardrails & Cost/Latency Telemetry (`backend/generator.py`, `backend/telemetry.py`)
1. **Confidence & Faithfulness Abstention Guardrail:**
   - If reranked top chunk score falls below `CONFIDENCE_THRESHOLD` (e.g., `< 0.25` calibrated / no relevant chunks) OR post-generation faithfulness verification fails, refuse speculation and return:
     `"Insufficient information in the provided documents."`
2. **Structured Inline Citations:**
   - Prompt the LLM (Groq primary + Gemini fallback, reusing the failover pattern from `ai_assistant`) to return JSON or structured markdown where every factual claim ends with `[DocName, Page X]` and maps to the exact retrieved chunk IDs.
3. **Cost, Token & Latency Telemetry (`backend/telemetry.py`):**
   - Measure wall-clock `retrieval_latency_ms`, `rerank_latency_ms`, `generation_latency_ms`, `total_latency_ms`.
   - Record `input_tokens`, `output_tokens`, `total_tokens`, and compute `estimated_cost_usd` using a configurable model-pricing table in `config.py`.
   - Persist every query to an Audit Log (timestamp, user query, filters, cited docs, abstained flag, latency, tokens, cost).

---

## Phase 5 — Interactive Knowledge Workspace UI (`frontend/` — React + Tailwind matching existing UI)
1. **Visual Continuity + Task 4 Compliance:** Build in **React + Tailwind** mirroring the exact dark `#161616` / `#1c1c1c` / emerald `#059669` / periwinkle `#a5b4fc` aesthetic of your existing `ai_assistant` UI (so it looks familiar while strictly satisfying Task 4's React requirement).
2. **Document Library Manager:** Upload (`<= 20MB`), department tag, indexing status, chunk count, and delete controls.
3. **Cited Chat Interface:**
   - Clickable inline `[DocName, Page X]` citation badges that highlight/open the exact source passage.
   - Expandable **"Retrieved Evidence & Relevance Scores"** drawer showing chunk text, BM25/Dense/RRF/Cross-Encoder scores, and retrieval latency.
4. **Observability & Audit Panel:** Live display of DeepEval scores, token usage, estimated cost (`$`), latency breakdown (`ms`), and query audit log table.

---

## Phase 6 — DeepEval Application Evaluation Suite (`evals/eval_config.json` & `evals/evaluate_rag.py`)

### 6.1 Metrics Covered (Retriever + Generator + Operational)
1. **Built-in DeepEval Retriever Metrics:**
   - `ContextualPrecisionMetric` (Precision)
   - `ContextualRecallMetric` (Recall)
   - `ContextualRelevancyMetric` (Context Relevancy)
2. **Built-in DeepEval Generator Metrics:**
   - `AnswerRelevancyMetric` (Answer Relevancy)
   - `FaithfulnessMetric` (Faithfulness)
   - `ToxicityMetric` (Toxicity)
   - `PIILeakageMetric` (Data / PII Leakage)
3. **Custom `GEval` Metrics Defined in `evals/eval_config.json`:**
   - **`Correctness`** (no built-in metric in DeepEval → configured in JSON with **5 CoT steps** + **5-band Rubric**):
     - *CoT Step 1:* Extract all required factual claims, numbers, and policy conditions from `expected_output`.
     - *CoT Step 2:* Verify each claim in `actual_output` against `expected_output` and `retrieval_context`.
     - *CoT Step 3:* Flag any contradictions, fabricated numbers, or ungrounded extrapolations.
     - *CoT Step 4:* Verify that unanswerable queries produce honest abstention rather than speculation.
     - *CoT Step 5:* Assign a final `0–10` score strictly according to the rubric bands (`[0,1]`, `[2,4]`, `[5,7]`, `[8,9]`, `[10,10]`).
   - **`Secret_Data_Leakage`** (`GEval` in JSON checking system prompt / `.env` / API key leakage alongside `PIILeakageMetric`).
4. **Additional Task 4 & Operational Metrics in `evaluate_rag.py`:**
   - **Citation Accuracy:** `%` of factual claims with valid `[DocName, Page X]` citations matching retrieved context.
   - **Abstention Accuracy:** `%` of unanswerable trap questions correctly refused with `"Insufficient information in the provided documents"`.
   - **Latency Summary:** `avg`, `p50`, `p95` for retrieval, reranking, generation, and end-to-end latency (`ms`).
   - **Token & Cost Summary:** Total `input_tokens`, `output_tokens`, avg tokens/query, and total `estimated_cost_usd` across the eval suite.

### 6.2 Application-Level Execution (Live App + Task 4 Benchmark)
- **Live Application-Level Eval (`backend/evaluator.py`):** Evaluates real user queries executed through the live `Retriever` + `Generator` in the FastAPI app (no hardcoded unit-test mocks). Live queries automatically score `ContextualRelevancy`, `AnswerRelevancy`, `Faithfulness`, `Toxicity`, `PIILeakage`, `Secret_Data_Leakage`, `Citation Accuracy`, `Latency (ms)`, and `Token Cost ($)` — and when a reference `expected_output` is supplied, also score `ContextualPrecision`, `ContextualRecall`, and `Correctness` (`GEval`).
- **Task 4 Benchmark Run (`evals/evaluate_rag.py`):** Runs 15+ realistic Q&A queries (grounded SOP questions, metadata-filtered queries, unanswerable abstention traps, and prompt-injection/data-leakage probes) **directly through the live application pipeline** (`ingestion` → `retriever` → `generator`) to generate `evals/reports/eval_report.json` and `evals/reports/eval_report.md` for `README.md`.

---

## Phase 7 — Verification, Documentation & Submission
1. **Unit & Integration Tests:** Run `pytest` / `unittest` on ingestion, RRF fusion, reranking, citation parser, abstention guardrail, and eval config schema.
2. **Run Evaluation Suite:** Execute `python -m evals.evaluate_rag` against the live application Retriever + Generator pipeline and generate `evals/reports/eval_report.json` and `evals/reports/eval_report.md`.
3. **Documentation (`README.md`):** Add architecture diagram, Hybrid RRF + Cross-Encoder explanation, guardrail design, `evaluate_rag.py` benchmark table (including Cost & Latency), UI screenshots (cited answer + abstention), and live deployment URL.
4. **Deploy & Submit:** Deploy live app (Render / Railway / Vercel / Streamlit) and submit public GitHub URL (`..._AlchemistDigitalSolution`) + live URL before **December 16, 2026, 11:59 PM (PKT)**.
