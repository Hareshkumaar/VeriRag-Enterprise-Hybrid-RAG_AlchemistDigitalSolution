import { AlertTriangle, FileText, X } from "lucide-react";
import { EvidenceItem, StageTimes } from "../api";

interface EvidenceProps {
  evidence: EvidenceItem[];
  stageTimes?: StageTimes | null;
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string | null) => void;
}

export function Evidence({
  evidence,
  stageTimes,
  selectedChunkId,
  onSelectChunk,
}: EvidenceProps) {
  if (!evidence.length) {
    return (
      <div className="rounded-xl border border-[#253544] bg-[#101722] p-4 text-sm text-[#9aaec0]">
        No retrieved evidence chunks for this query.
      </div>
    );
  }

  return (
    <div className="space-y-3 rounded-xl border border-[#253544] bg-[#101722] p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#253544] pb-2">
        <div className="flex items-center gap-2">
          <FileText className="h-4 w-4 text-[#39b9ed]" />
          <h3 className="text-sm font-semibold text-[#edf5ff]">
            Retrieved Evidence & Relevance Scores ({evidence.length})
          </h3>
        </div>
        {stageTimes && (
          <div className="flex flex-wrap gap-2 text-xs text-[#9aaec0]">
            <span>Dense: {stageTimes.dense_ms}ms</span>
            <span>Sparse: {stageTimes.sparse_ms}ms</span>
            <span>RRF: {stageTimes.fusion_ms}ms</span>
            <span>Rerank: {stageTimes.rerank_ms}ms</span>
            <span className="text-[#68d9b2] font-medium">Total: {stageTimes.total_ms}ms</span>
          </div>
        )}
      </div>

      <div className="space-y-2.5 max-h-[420px] overflow-y-auto pr-1">
        {evidence.map((item) => {
          const isSelected = selectedChunkId === item.chunk_id;
          return (
            <div
              key={item.chunk_id}
              id={`evidence-${item.chunk_id}`}
              className={`rounded-lg border p-3 transition-colors ${
                isSelected
                  ? "border-[#39b9ed] bg-[#153b52]/50"
                  : "border-[#253544] bg-[#0b0d12]"
              }`}
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold text-[#65c9ef]">
                      {item.document_name}
                    </span>
                    <span className="rounded bg-[#152a3b] px-1.5 py-0.5 text-[11px] text-[#9edcff]">
                      {item.department}
                    </span>
                    <span className="text-[11px] text-[#9aaec0]">{item.source_locator}</span>
                  </div>
                  <div className="mt-0.5 text-[11px] text-[#9aaec0]/80">
                    Section: {item.section_heading} · ID: <code>{item.chunk_id}</code>
                  </div>
                </div>

                <div className="flex items-center gap-1.5">
                  {item.flagged_injection && (
                    <span className="inline-flex items-center gap-1 rounded bg-amber-500/20 px-2 py-0.5 text-[11px] text-amber-300">
                      <AlertTriangle className="h-3 w-3" />
                      Injection Flagged
                    </span>
                  )}
                  {isSelected && (
                    <button
                      type="button"
                      onClick={() => onSelectChunk(null)}
                      aria-label="Clear highlight"
                      className="rounded p-0.5 text-[#9aaec0] hover:bg-[#152a3b] hover:text-white"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>
              </div>

              <div className="mt-2 flex flex-wrap gap-2 text-[11px] font-mono text-[#edf5ff]">
                <span className="rounded bg-[#111b28] px-2 py-0.5 border border-[#253544]">
                  Rerank: <strong className="text-[#68d9b2]">{item.reranker_score.toFixed(4)}</strong>
                </span>
                <span className="rounded bg-[#111b28] px-2 py-0.5 border border-[#253544]">
                  RRF: {item.rrf_score.toFixed(5)}
                </span>
                <span className="rounded bg-[#111b28] px-2 py-0.5 border border-[#253544]">
                  Dense: {item.dense_similarity !== null ? `${item.dense_similarity.toFixed(4)} (#${item.dense_rank})` : "—"}
                </span>
                <span className="rounded bg-[#111b28] px-2 py-0.5 border border-[#253544]">
                  BM25: {item.sparse_score !== null ? `${item.sparse_score.toFixed(3)} (#${item.sparse_rank})` : "—"}
                </span>
              </div>

              <pre className="mt-2 whitespace-pre-wrap break-words font-sans text-xs leading-relaxed text-[#edf5ff]/90">
                {item.text}
              </pre>
            </div>
          );
        })}
      </div>
    </div>
  );
}
