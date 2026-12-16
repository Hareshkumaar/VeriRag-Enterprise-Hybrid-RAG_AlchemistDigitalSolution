import { ArrowRight } from "lucide-react";
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { DocumentItem, MetricsResponse, api } from "../api";
import { MetricCard } from "../components/MetricCard";

interface OverviewProps {
  documents: DocumentItem[];
}

export function Overview({ documents }: OverviewProps) {
  const navigate = useNavigate();
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);

  useEffect(() => {
    api.getMetrics().then(setMetrics).catch(() => setMetrics(null));
  }, []);

  const readyDocs = documents.filter((d) => d.status === "ready").length;
  const totalQueries = metrics?.live.total_queries ?? 0;
  const totalCost = metrics?.live.total_cost_usd ?? 0;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-[#edf5ff]">Workspace</h1>
        <p className="text-xs text-[#9aaec0]">
          Monitor retrieval diagnostics, run 15-case benchmarks, and inspect audit telemetry.
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <MetricCard label="Ready Documents" value={readyDocs} sublabel="Knowledge library" accent="green" />
        <MetricCard label="Recorded Queries" value={totalQueries} sublabel="Audit log entries" accent="cyan" />
        <MetricCard
          label="Estimated Cost"
          value={`$${totalCost.toFixed(4)}`}
          sublabel="Server-tracked usage"
          accent="purple"
        />
      </div>

      <div className="grid gap-3 max-w-3xl">
        <button
          type="button"
          onClick={() => navigate("/observability")}
          className="flex items-center justify-between rounded-xl border border-[#253544] bg-[#111b28] p-5 text-left hover:border-[#4aa8d0] transition-colors"
        >
          <div>
            <div className="text-sm font-semibold text-[#edf5ff]">Usage & activity</div>
            <div className="text-xs text-[#9aaec0]">
              Tokens, cost, stage latency charts, and query history
            </div>
          </div>
          <ArrowRight className="h-4 w-4 text-[#39b9ed]" />
        </button>

        <button
          type="button"
          onClick={() => navigate("/evaluation")}
          className="flex items-center justify-between rounded-xl border border-[#253544] bg-[#111b28] p-5 text-left hover:border-[#4aa8d0] transition-colors"
        >
          <div>
            <div className="text-sm font-semibold text-[#edf5ff]">Evaluation Studio</div>
            <div className="text-xs text-[#9aaec0]">
              Run and inspect the 15-case DeepEval & GEval benchmark
            </div>
          </div>
          <ArrowRight className="h-4 w-4 text-[#39b9ed]" />
        </button>

        <button
          type="button"
          onClick={() => navigate("/retrieval")}
          className="flex items-center justify-between rounded-xl border border-[#253544] bg-[#111b28] p-5 text-left hover:border-[#4aa8d0] transition-colors"
        >
          <div>
            <div className="text-sm font-semibold text-[#edf5ff]">Retrieval Inspector</div>
            <div className="text-xs text-[#9aaec0]">
              LangGraph stage trace, RRF ranks, and cross-encoder scores
            </div>
          </div>
          <ArrowRight className="h-4 w-4 text-[#39b9ed]" />
        </button>
      </div>
    </div>
  );
}
