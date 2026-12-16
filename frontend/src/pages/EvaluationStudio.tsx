import { ArrowLeft, Play, RefreshCw, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { BenchmarkStatusResponse, api } from "../api";

export function EvaluationStudio() {
  const navigate = useNavigate();
  const [status, setStatus] = useState<BenchmarkStatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [skipJudge, setSkipJudge] = useState(false);
  const [selectedCase, setSelectedCase] = useState<any | null>(null);

  const loadStatus = async () => {
    setError(null);
    try {
      const res = await api.getBenchmarkStatus();
      setStatus(res);
    } catch (err: any) {
      setError(err.message || "Failed to load benchmark status (check Admin Token).");
    }
  };

  useEffect(() => {
    loadStatus();
  }, []);

  useEffect(() => {
    if (status?.status !== "running") return;
    const id = setInterval(loadStatus, 3000);
    return () => clearInterval(id);
  }, [status?.status]);

  const handleRun = async () => {
    setError(null);
    try {
      const res = await api.runBenchmark(skipJudge);
      setStatus(res);
    } catch (err: any) {
      setError(err.message || "Failed to start benchmark.");
    }
  };

  const report = status?.latest_report;

  return (
    <div className="space-y-5">
      <button
        type="button"
        onClick={() => navigate("/workspace")}
        className="inline-flex items-center gap-1.5 text-xs text-[#9aaec0] hover:text-white"
      >
        <ArrowLeft className="h-3.5 w-3.5" /> Workspace
      </button>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#edf5ff]">Evaluation Studio</h1>
          <p className="text-xs text-[#9aaec0]">
            15 held-out benchmark cases · DeepEval & JSON-configured GEval metrics.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <label className="inline-flex items-center gap-1.5 text-xs text-[#9aaec0]">
            <input
              type="checkbox"
              checked={skipJudge}
              onChange={(e) => setSkipJudge(e.target.checked)}
              className="rounded border-[#253544]"
            />
            Skip LLM Judge
          </label>
          <button
            type="button"
            onClick={loadStatus}
            className="inline-flex items-center gap-1 rounded-lg border border-[#253544] bg-[#111b28] px-3 py-1.5 text-xs text-[#edf5ff]"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
          <button
            type="button"
            disabled={status?.status === "running"}
            onClick={handleRun}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#169bd1] px-4 py-2 text-xs font-medium text-white hover:bg-[#39b9ed] disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5" />
            {status?.status === "running" ? "Running 15 Cases..." : "Run 15-Case Benchmark"}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-800/60 bg-red-950/40 px-3 py-2 text-xs text-red-300">
          {error}
        </div>
      )}

      {status?.error && (
        <div className="rounded-lg border border-red-800/60 bg-red-950/40 px-3 py-2 text-xs text-red-300">
          Benchmark error: {status.error}
        </div>
      )}

      {!report ? (
        <div className="rounded-xl border border-[#253544] bg-[#111b28] p-6 text-xs text-[#9aaec0]">
          No benchmark report available yet. Click <strong>Run 15-Case Benchmark</strong> above or
          run <code>python -m evals.evaluate_rag</code>.
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="rounded-xl border border-[#253544] bg-[#111b28] p-5 overflow-x-auto">
            <h2 className="text-sm font-semibold text-[#edf5ff] mb-3">
              Test Cases ({report.successful_cases}/{report.total_cases})
            </h2>
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#253544] text-[#9aaec0]">
                <tr>
                  <th className="py-2 pr-2">Case</th>
                  <th className="py-2 pr-2">Category</th>
                  <th className="py-2 pr-2">Outcome</th>
                  <th className="py-2 text-right">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#253544]/60">
                {(report.cases || []).map((c: any) => (
                  <tr key={c.id}>
                    <td className="py-2 pr-2 font-mono text-[11px] text-[#edf5ff]">{c.id}</td>
                    <td className="py-2 pr-2 text-[#9aaec0]">{c.category}</td>
                    <td className="py-2 pr-2">
                      {c.error ? (
                        <span className="text-red-300">Error</span>
                      ) : c.abstention_match ? (
                        <span className="text-[#68d9b2]">Pass</span>
                      ) : (
                        <span className="text-amber-300">Mismatch</span>
                      )}
                    </td>
                    <td className="py-2 text-right">
                      <button
                        type="button"
                        onClick={() => setSelectedCase(c)}
                        className="rounded border border-[#253544] px-2 py-0.5 text-[11px] text-[#9edcff] hover:border-[#4aa8d0]"
                      >
                        View
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-xl border border-[#253544] bg-[#111b28] p-5 space-y-3">
            <h2 className="text-sm font-semibold text-[#edf5ff]">DeepEval & Guardrail Metrics</h2>
            <div className="space-y-2 text-xs">
              {Object.entries(report.deepeval_metrics || {}).map(([name, val]: [string, any]) => (
                <div
                  key={name}
                  className="flex items-center justify-between rounded-lg bg-[#0b0d12] px-3 py-2 border border-[#253544]"
                >
                  <span className="text-[#9aaec0]">{name}</span>
                  <span className="font-mono text-[#edf5ff]">
                    {val.mean !== null && val.mean !== undefined ? val.mean : "N/A"} ({val.count})
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {selectedCase && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="w-full max-w-2xl max-h-[85vh] overflow-y-auto rounded-2xl border border-[#253544] bg-[#101722] p-5 space-y-3 text-xs">
            <div className="flex items-center justify-between border-b border-[#253544] pb-2">
              <div>
                <div className="font-mono text-sm font-semibold text-[#edf5ff]">{selectedCase.id}</div>
                <div className="text-[11px] text-[#9aaec0]">Category: {selectedCase.category}</div>
              </div>
              <button
                type="button"
                onClick={() => setSelectedCase(null)}
                aria-label="Close case details"
                className="rounded-lg border border-[#253544] p-1 text-[#9aaec0] hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div>
              <div className="text-[#9aaec0] mb-1">Question</div>
              <div className="rounded-lg bg-[#0b0d12] p-2.5 text-[#edf5ff]">{selectedCase.question}</div>
            </div>
            <div>
              <div className="text-[#9aaec0] mb-1">Actual Output</div>
              <div className="rounded-lg bg-[#0b0d12] p-2.5 text-[#edf5ff]">{selectedCase.actual_output || selectedCase.error}</div>
            </div>
            <div className="flex flex-wrap gap-3 text-[11px] text-[#9aaec0]">
              <span>Abstained: {String(selectedCase.abstained)}</span>
              <span>Citation Validity: {selectedCase.citation_validity ?? "N/A"}</span>
              <span>Latency: {selectedCase.stage_times?.total_ms ?? "N/A"}ms</span>
            </div>
            {selectedCase.deepeval && Object.keys(selectedCase.deepeval).length > 0 && (
              <div className="space-y-1.5">
                <div className="text-[#9aaec0]">DeepEval Metric Details</div>
                {Object.entries(selectedCase.deepeval).map(([k, v]: [string, any]) => (
                  <div key={k} className="rounded-lg border border-[#253544] bg-[#0b0d12] p-2.5">
                    <div className="flex justify-between font-medium">
                      <span className="text-[#edf5ff]">{k}</span>
                      <span className={v.passed ? "text-[#68d9b2]" : "text-amber-300"}>
                        {v.score !== null && v.score !== undefined ? v.score : "N/A"}
                      </span>
                    </div>
                    {v.reason && <p className="mt-1 text-[11px] text-[#9aaec0]">{v.reason}</p>}
                    {v.error && <p className="mt-1 text-[11px] text-red-300">{v.error}</p>}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
