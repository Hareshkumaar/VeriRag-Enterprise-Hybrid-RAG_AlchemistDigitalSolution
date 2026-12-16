export interface DocumentItem {
  document_id: string;
  document_name: string;
  department: string;
  file_ext: string;
  file_size_bytes: number;
  status: string;
  chunk_count: number;
  uploaded_at: string;
  error_message?: string | null;
}

export interface CitationItem {
  chunk_id: string;
  label: string;
  document_id: string;
  document_name: string;
  department: string;
  section_heading: string;
  page_number: number | null;
  source_locator: string;
  text: string;
}

export interface EvidenceItem {
  chunk_id: string;
  document_id: string;
  document_name: string;
  department: string;
  section_heading: string;
  page_number: number | null;
  source_locator: string;
  text: string;
  flagged_injection: boolean;
  dense_rank: number | null;
  dense_similarity: number | null;
  sparse_rank: number | null;
  sparse_score: number | null;
  rrf_score: number;
  reranker_score: number;
}

export interface StageEvent {
  node: string;
  status: string;
  attempt: number;
  elapsed_ms: number;
  detail?: string | null;
}

export interface StageTimes {
  dense_ms: number;
  sparse_ms: number;
  fusion_ms: number;
  retrieval_ms: number;
  rerank_ms: number;
  generation_ms: number;
  verification_ms: number;
  total_ms: number;
}

export interface ChatResponse {
  query_id: string;
  answer: string;
  abstained: boolean;
  abstention_reason: string | null;
  citations: CitationItem[];
  evidence: EvidenceItem[];
  telemetry: {
    stage_times: StageTimes;
    input_tokens: number | null;
    output_tokens: number | null;
    cost_usd: number | null;
    usage_estimated: boolean;
    pricing_date: string;
    model_used: string | null;
    attempt_count?: number;
    stage_events?: StageEvent[];
    verification_reasons?: string[];
    refined_query?: string | null;
  };
  evaluation_status: string;
}

export interface HealthResponse {
  status: string;
  ready_documents: number;
  ready_chunks: number;
  models: {
    generation_primary: string;
    generation_fallback: string | null;
    embedding: string;
    reranker: string;
  };
  auto_live_eval: boolean;
  admin_protected: boolean;
}

export interface AuditRecord {
  query_id: string;
  created_at: string;
  question: string;
  filters: { document_ids?: string[] | null; department?: string | null };
  outcome: string;
  abstention_reason: string | null;
  answer: string;
  cited_chunks: CitationItem[];
  stage_times: StageTimes;
  input_tokens: number | null;
  output_tokens: number | null;
  cost_usd: number | null;
  usage_estimated: boolean;
  model_used: string | null;
  attempt_count?: number;
  stage_events?: StageEvent[];
  verification_reasons?: string[];
  error_message: string | null;
  evaluation?: {
    query_id: string;
    status: string;
    scores: Record<
      string,
      { score: number | null; passed: boolean | null; reason?: string | null; error?: string | null }
    >;
    judge_cost_usd: number | null;
    error_message: string | null;
  } | null;
}

export interface MetricsResponse {
  live: {
    total_queries: number;
    outcomes: { answered: number; abstained: number; error: number };
    tokens: { input_tokens: number; output_tokens: number };
    total_cost_usd: number;
    latency_ms: { mean: number; p50: number; p95: number };
    live_evaluation: {
      total: number;
      completed: number;
      pending: number;
      error: number;
      judge_cost_usd: number;
    };
  };
  latest_benchmark: Record<string, any> | null;
}

export interface BenchmarkStatusResponse {
  status: "idle" | "running" | "completed" | "error";
  started_at: string | null;
  finished_at: string | null;
  error: string | null;
  latest_report: Record<string, any> | null;
}

const ADMIN_TOKEN_KEY = "verirag_admin_token";

export function getAdminToken(): string {
  return sessionStorage.getItem(ADMIN_TOKEN_KEY) || "";
}

export function setAdminToken(token: string): void {
  if (token) {
    sessionStorage.setItem(ADMIN_TOKEN_KEY, token);
  } else {
    sessionStorage.removeItem(ADMIN_TOKEN_KEY);
  }
}

async function apiFetch<T>(url: string, init: RequestInit = {}, includeAdmin = false): Promise<T> {
  const headers = new Headers(init.headers);
  if (includeAdmin) {
    const token = getAdminToken();
    if (token) {
      headers.set("X-Admin-Token", token);
    }
  }
  const resp = await fetch(url, { ...init, headers });
  if (!resp.ok) {
    let msg = `Request failed (${resp.status})`;
    try {
      const body = await resp.json();
      if (body?.detail) msg = body.detail;
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  health: () => apiFetch<HealthResponse>("/api/health"),
  listDocuments: (department?: string) => {
    const qs = department ? `?department=${encodeURIComponent(department)}` : "";
    return apiFetch<{ documents: DocumentItem[] }>(`/api/documents${qs}`);
  },
  uploadDocument: (file: File, department: string) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("department", department);
    return apiFetch<any>("/api/documents", { method: "POST", body: fd }, true);
  },
  deleteDocument: (documentId: string) =>
    apiFetch<{ deleted: boolean; document_id: string }>(
      `/api/documents/${encodeURIComponent(documentId)}`,
      { method: "DELETE" },
      true
    ),
  getChunk: (chunkId: string) =>
    apiFetch<{
      chunk_id: string;
      document_id: string;
      document_name: string;
      department: string;
      section_heading: string;
      page_number: number | null;
      source_locator: string;
      text: string;
      flagged_injection: boolean;
    }>(`/api/chunks/${encodeURIComponent(chunkId)}`),
  chat: (question: string, documentIds?: string[], department?: string) =>
    apiFetch<ChatResponse>("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        document_ids: documentIds?.length ? documentIds : null,
        department: department || null,
      }),
    }),
  chatStream: async (
    question: string,
    documentIds: string[] | undefined,
    department: string | undefined,
    onStage: (evt: StageEvent) => void
  ): Promise<ChatResponse> => {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        document_ids: documentIds?.length ? documentIds : null,
        department: department || null,
      }),
    });
    if (!resp.ok || !resp.body) {
      throw new Error(`Stream request failed (${resp.status})`);
    }
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let finalResp: ChatResponse | null = null;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        const lines = block.split("\n");
        let evtType = "message";
        let dataStr = "";
        for (const line of lines) {
          if (line.startsWith("event: ")) evtType = line.slice(7).trim();
          if (line.startsWith("data: ")) dataStr += line.slice(6);
        }
        if (!dataStr) continue;
        const parsed = JSON.parse(dataStr);
        if (evtType === "stage") {
          onStage(parsed as StageEvent);
        } else if (evtType === "final") {
          finalResp = parsed as ChatResponse;
        } else if (evtType === "error") {
          throw new Error(parsed.detail || "Pipeline error");
        }
      }
    }
    if (!finalResp) {
      throw new Error("Stream ended without a verified response.");
    }
    return finalResp;
  },
  getAudit: (limit = 25, offset = 0) =>
    apiFetch<{ total: number; items: AuditRecord[] }>(
      `/api/audit?limit=${limit}&offset=${offset}`,
      {},
      true
    ),
  getMetrics: () => apiFetch<MetricsResponse>("/api/metrics", {}, true),
  retryEvaluate: (queryId: string) =>
    apiFetch<any>(`/api/evaluate/${encodeURIComponent(queryId)}`, { method: "POST" }, true),
  runBenchmark: (skipJudge = false) =>
    apiFetch<BenchmarkStatusResponse>(
      "/api/benchmark/run",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ skip_judge: skipJudge }),
      },
      true
    ),
  getBenchmarkStatus: () =>
    apiFetch<BenchmarkStatusResponse>("/api/benchmark/status", {}, true),
};
