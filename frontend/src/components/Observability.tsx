import React, { useEffect, useState } from "react";
import { Activity, RefreshCw, Play, Download, ChevronDown, ChevronUp } from "lucide-react";
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { AuditRecord, MetricsResponse, api } from "../api";
import { MetricCard } from "./MetricCard";

const PAGE_SIZE = 15;

export function Observability() {
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [audit, setAudit] = useState<AuditRecord[]>([]);
  const [totalAudit, setTotalAudit] = useState(0);
  const [offset, setOffset] = useState(0);
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retryingId, setRetryingId] = useState<string | null>(null);

  const loadData = async (nextOffset = offset) => {
    setError(null);
    try {
      const [m, a] = await Promise.all([api.getMetrics(), api.getAudit(PAGE_SIZE, nextOffset)]);
      setMetrics(m);
      setAudit(a.items);
      setTotalAudit(a.total);
    } catch (err: any) {
      setError(err.message || "Failed to load observability data (check Admin Token).");
    }
  };

  useEffect(() => {
    loadData(offset);
  }, [offset]);

  const exportAuditJson = () => {
    const blob = new Blob([JSON.stringify({ total: totalAudit, offset, items: audit }, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "verirag-audit-export.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleRetryEval = async (queryId: string) => {
    setRetryingId(queryId);
    try {
      await api.retryEvaluate(queryId);
      await loadData();
    } catch (err: any) {
      setError(err.message || "Evaluation retry failed");
    } finally {
      setRetryingId(null);
    }
  };

  const bench = metrics?.latest_benchmark;
  const latestTimes = audit[0]?.stage_times;
  const chartData = latestTimes
    ? [
        { stage: "Dense", ms: latestTimes.dense_ms },
        { stage: "Sparse", ms: latestTimes.sparse_ms },
        { stage: "RRF", ms: latestTimes.fusion_ms },
        { stage: "Rerank", ms: latestTimes.rerank_ms },
        { stage: "Generate", ms: latestTimes.generation_ms },
        { stage: "Verify", ms: latestTimes.verification_ms },
      ]
    : [];

  return (
    <div className="space-y-5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Activity className="h-4 w-4 text-[#39b9ed]" />
          <h2 className="text-sm font-semibold text-[#edf5ff]">Audit & Observability</h2>
        </div>
        <button
          type="button"
          onClick={() => loadData(offset)}
          className="inline-flex items-center gap-1 rounded-lg border border-[#253544] bg-[#111b28] px-3 py-1.5 text-xs text-[#edf5ff] hover:border-[#4aa8d0]"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh
        </button>
      </div>

      {error && (
        <div className="rounded-lg border border-red-800/60 bg-red-950/40 px-3 py-2 text-xs text-red-300">
          {error}
        </div>
      )}

      {metrics && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <MetricCard
            label="Total Queries"
            value={metrics.live.total_queries}
            sublabel={`Ans: ${metrics.live.outcomes.answered} · Abs: ${metrics.live.outcomes.abstained}`}
            accent="cyan"
          />
          <MetricCard
            label="Mean Latency"
            value={`${metrics.live.latency_ms.mean} ms`}
            sublabel={`p50: ${metrics.live.latency_ms.p50}ms · p95: ${metrics.live.latency_ms.p95}ms`}
            accent="green"
          />
          <MetricCard
            label="App Cost (USD)"
            value={`$${metrics.live.total_cost_usd.toFixed(6)}`}
            sublabel={`${metrics.live.tokens.input_tokens} in / ${metrics.live.tokens.output_tokens} out`}
            accent="purple"
          />
          <MetricCard
            label="Live DeepEval Jobs"
            value={`${metrics.live.live_evaluation.completed} / ${metrics.live.live_evaluation.total}`}
            sublabel={`Judge cost: $${metrics.live.live_evaluation.judge_cost_usd.toFixed(6)}`}
            accent="green"
          />
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-xl border border-[#253544] bg-[#111b28] p-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[#39b9ed] mb-3">
            Latest Query Stage Latency (ms)
          </h3>
          {chartData.length === 0 ? (
            <div className="py-12 text-center text-xs text-[#9aaec0]">
              Run a query in Chat to view stage latency breakdown.
            </div>
          ) : (
            <div className="h-48 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData}>
                  <XAxis dataKey="stage" stroke="#9aaec0" fontSize={11} />
                  <YAxis stroke="#9aaec0" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#101722",
                      borderColor: "#253544",
                      color: "#edf5ff",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="ms" fill="#39b9ed" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="rounded-xl border border-[#253544] bg-[#111b28] p-5 space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[#a9baff]">
            Latest Offline Benchmark (15 Cases)
          </h3>
          {!bench ? (
            <div className="py-10 text-xs text-[#9aaec0]">
              No offline benchmark report generated yet. Run{" "}
              <code>python -m evals.evaluate_rag</code> or trigger it from Evaluation Studio.
            </div>
          ) : (
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div className="rounded-lg bg-[#0b0d12] p-3 border border-[#253544]">
                <div className="text-[#9aaec0]">Abstention Accuracy</div>
                <div className="mt-1 text-lg font-semibold text-[#68d9b2]">
                  {bench.guardrails?.abstention_accuracy ?? "N/A"}
                </div>
              </div>
              <div className="rounded-lg bg-[#0b0d12] p-3 border border-[#253544]">
                <div className="text-[#9aaec0]">Citation Validity</div>
                <div className="mt-1 text-lg font-semibold text-[#39b9ed]">
                  {bench.guardrails?.citation_validity ?? "N/A"}
                </div>
              </div>
              <div className="rounded-lg bg-[#0b0d12] p-3 border border-[#253544]">
                <div className="text-[#9aaec0]">Faithfulness / Recall</div>
                <div className="mt-1 text-sm font-semibold text-[#edf5ff]">
                  {bench.deepeval_metrics?.faithfulness?.mean ?? "N/A"} /{" "}
                  {bench.deepeval_metrics?.contextual_recall?.mean ?? "N/A"}
                </div>
              </div>
              <div className="rounded-lg bg-[#0b0d12] p-3 border border-[#253544]">
                <div className="text-[#9aaec0]">Cases Passed</div>
                <div className="mt-1 text-sm font-semibold text-[#edf5ff]">
                  {bench.successful_cases} / {bench.total_cases}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-[#253544] bg-[#111b28] p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <h3 className="text-sm font-semibold text-[#edf5ff]">
            Query Audit History ({totalAudit})
          </h3>
          <button
            type="button"
            onClick={exportAuditJson}
            disabled={audit.length === 0}
            className="inline-flex items-center gap-1 rounded-lg border border-[#253544] bg-[#101925] px-2.5 py-1 text-xs text-[#edf5ff] hover:border-[#4aa8d0] disabled:opacity-40"
          >
            <Download className="h-3.5 w-3.5" />
            Export JSON
          </button>
        </div>
        {audit.length === 0 ? (
          <div className="py-6 text-center text-xs text-[#9aaec0]">No queries recorded yet.</div>
        ) : (
          <div className="space-y-3">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-[#253544] text-[#9aaec0]">
                  <tr>
                    <th className="py-2 pr-3">Query</th>
                    <th className="py-2 pr-3">Outcome</th>
                    <th className="py-2 pr-3">Attempts</th>
                    <th className="py-2 pr-3">Latency</th>
                    <th className="py-2 pr-3">Live Eval</th>
                    <th className="py-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#253544]/60">
                  {audit.map((row) => {
                    const isExpanded = expandedId === row.query_id;
                    return (
                      <React.Fragment key={row.query_id}>
                        <tr>
                          <td className="py-2.5 pr-3 max-w-md">
                            <div className="truncate font-medium text-[#edf5ff]">{row.question}</div>
                            <div className="text-[11px] text-[#9aaec0] font-mono">{row.query_id}</div>
                          </td>
                          <td className="py-2.5 pr-3">
                            <span
                              className={`rounded px-2 py-0.5 text-[11px] ${
                                row.outcome === "answered"
                                  ? "bg-[#68d9b2]/15 text-[#68d9b2]"
                                  : row.outcome === "abstained"
                                  ? "bg-amber-500/20 text-amber-300"
                                  : "bg-red-500/20 text-red-300"
                              }`}
                            >
                              {row.outcome}
                            </span>
                          </td>
                          <td className="py-2.5 pr-3 font-mono text-[#edf5ff]">
                            {row.attempt_count ?? 1}
                          </td>
                          <td className="py-2.5 pr-3 font-mono text-[#edf5ff]">
                            {row.stage_times?.total_ms ?? 0}ms
                          </td>
                          <td className="py-2.5 pr-3 text-[#9aaec0]">
                            {row.evaluation?.status || "not run"}
                          </td>
                          <td className="py-2.5 text-right space-x-1.5">
                            <button
                              type="button"
                              onClick={() => setExpandedId(isExpanded ? null : row.query_id)}
                              className="inline-flex items-center gap-1 rounded border border-[#253544] px-2 py-1 text-[11px] text-[#9edcff] hover:border-[#4aa8d0]"
                            >
                              {isExpanded ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                              Details
                            </button>
                            <button
                              type="button"
                              disabled={retryingId === row.query_id}
                              onClick={() => handleRetryEval(row.query_id)}
                              className="inline-flex items-center gap-1 rounded border border-[#253544] px-2 py-1 text-[11px] text-[#edf5ff] hover:border-[#4aa8d0] disabled:opacity-40"
                            >
                              <Play className="h-3 w-3" />
                              {retryingId === row.query_id ? "Scoring..." : "Score"}
                            </button>
                          </td>
                        </tr>
                        {isExpanded && (
                          <tr>
                            <td colSpan={6} className="bg-[#0b0d12] p-3 text-[11px] text-[#9aaec0]">
                              <div className="space-y-1.5">
                                <div>
                                  <strong className="text-[#edf5ff]">Answer:</strong> {row.answer || row.error_message || "N/A"}
                                </div>
                                <div>
                                  <strong className="text-[#edf5ff]">Filters:</strong>{" "}
                                  <code>{JSON.stringify(row.filters)}</code> ·{" "}
                                  <strong className="text-[#edf5ff]">Model:</strong> {row.model_used || "N/A"} ·{" "}
                                  <strong className="text-[#edf5ff]">Citations:</strong> {row.cited_chunks?.length || 0}
                                </div>
                                {row.verification_reasons && row.verification_reasons.length > 0 && (
                                  <div>
                                    <strong className="text-[#edf5ff]">Verification Notes:</strong>{" "}
                                    {row.verification_reasons.join(" | ")}
                                  </div>
                                )}
                              </div>
                            </td>
                          </tr>
                        )}
                      </React.Fragment>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {totalAudit > PAGE_SIZE && (
              <div className="flex items-center justify-between pt-2 text-xs text-[#9aaec0]">
                <span>
                  Showing {offset + 1}–{Math.min(offset + PAGE_SIZE, totalAudit)} of {totalAudit}
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={offset === 0}
                    onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
                    className="rounded border border-[#253544] px-2.5 py-1 disabled:opacity-40"
                  >
                    Previous
                  </button>
                  <button
                    type="button"
                    disabled={offset + PAGE_SIZE >= totalAudit}
                    onClick={() => setOffset((o) => o + PAGE_SIZE)}
                    className="rounded border border-[#253544] px-2.5 py-1 disabled:opacity-40"
                  >
                    Next
                  </button>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
