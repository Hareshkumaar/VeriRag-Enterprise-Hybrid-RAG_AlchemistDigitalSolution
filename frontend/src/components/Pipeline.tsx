import { StageEvent } from "../api";

const PIPELINE_NODES = [
  { id: "validate", label: "Validate" },
  { id: "retrieve", label: "Retrieve" },
  { id: "fuse", label: "RRF Fusion" },
  { id: "rerank", label: "Rerank" },
  { id: "confidence_gate", label: "Gate" },
  { id: "generate", label: "Generate" },
  { id: "verify", label: "Verify" },
  { id: "finalize", label: "Finalize" },
];

interface PipelineProps {
  events: StageEvent[];
  running?: boolean;
}

export function Pipeline({ events, running = false }: PipelineProps) {
  const latestByNode = new Map<string, StageEvent>();
  for (const ev of events) {
    latestByNode.set(ev.node, ev);
  }
  const hasRetry = events.some((e) => e.node === "correct");

  return (
    <div className="space-y-2">
      <div className="grid grid-cols-2 sm:flex sm:flex-wrap gap-2">
        {PIPELINE_NODES.map((n) => {
          const ev = latestByNode.get(n.id);
          const isDone = ev && ["done", "pass"].includes(ev.status);
          const isWarn = ev && ["retry", "blocked", "abstain", "error", "exhausted"].includes(ev.status);
          const cls = isDone
            ? "border-[#2c718c] bg-[#123343] text-[#76e4ff]"
            : isWarn
            ? "border-amber-600/60 bg-amber-950/30 text-amber-300"
            : running
            ? "border-[#253544] bg-[#101722] text-[#9aaec0]"
            : "border-[#253544] bg-[#101722] text-[#9aaec0]/70";

          return (
            <div
              key={n.id}
              className={`flex-1 min-w-[82px] rounded-lg border px-2 py-2.5 text-center text-xs transition-colors ${cls}`}
            >
              <div className="font-medium">
                {isDone ? "✓ " : ""}
                {n.label}
              </div>
              {ev && (
                <div className="mt-0.5 text-[10px] opacity-80 font-mono">{ev.elapsed_ms}ms</div>
              )}
            </div>
          );
        })}
      </div>
      {hasRetry && (
        <div className="text-[11px] text-[#a9baff]">
          Corrective RAG loop triggered ({Math.max(...events.map((e) => e.attempt))} attempts).
        </div>
      )}
    </div>
  );
}
