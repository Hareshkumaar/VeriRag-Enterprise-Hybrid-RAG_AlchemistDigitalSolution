import { ArrowLeft } from "lucide-react";
import { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { ChatResponse } from "../api";
import { Evidence } from "../components/Evidence";
import { Pipeline } from "../components/Pipeline";

interface RetrievalInspectorProps {
  lastResponse: ChatResponse | null;
}

export function RetrievalInspector({ lastResponse }: RetrievalInspectorProps) {
  const navigate = useNavigate();
  const location = useLocation();
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);

  const resp: ChatResponse | null =
    (location.state as { response?: ChatResponse } | null)?.response || lastResponse;

  return (
    <div className="space-y-5">
      <button
        type="button"
        onClick={() => navigate("/workspace")}
        className="inline-flex items-center gap-1.5 text-xs text-[#9aaec0] hover:text-white"
      >
        <ArrowLeft className="h-3.5 w-3.5" /> Workspace
      </button>

      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-[#edf5ff]">Retrieval Inspector</h1>
        <p className="text-xs text-[#9aaec0]">
          Inspect actual LangGraph execution stages, BM25/Dense/RRF fusion, and Cross-Encoder scores.
        </p>
      </div>

      {!resp ? (
        <div className="rounded-xl border border-[#253544] bg-[#111b28] p-6 text-xs text-[#9aaec0]">
          No query trace selected yet. Ask a question in{" "}
          <button
            type="button"
            onClick={() => navigate("/chat")}
            className="text-[#39b9ed] underline"
          >
            Chat
          </button>{" "}
          and click <strong>Inspect retrieval ↗</strong>.
        </div>
      ) : (
        <div className="space-y-4">
          <div className="rounded-xl border border-[#253544] bg-[#111b28] p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-[#edf5ff]">LangGraph Stage Trace</h2>
              <span className="font-mono text-[11px] text-[#9edcff]">
                Query ID: {resp.query_id} · Attempts: {resp.telemetry.attempt_count ?? 1}
              </span>
            </div>
            <Pipeline events={resp.telemetry.stage_events || []} />
            {resp.telemetry.refined_query && (
              <div className="text-xs text-[#9aaec0]">
                Active Search Query: <code className="text-[#edf5ff]">{resp.telemetry.refined_query}</code>
              </div>
            )}
          </div>

          <Evidence
            evidence={resp.evidence}
            stageTimes={resp.telemetry.stage_times}
            selectedChunkId={selectedChunkId}
            onSelectChunk={setSelectedChunkId}
          />
        </div>
      )}
    </div>
  );
}
