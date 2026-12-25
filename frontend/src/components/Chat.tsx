import React, { useState } from "react";
import { ArrowUp, ChevronDown, ChevronUp, ShieldAlert, CheckCircle2, Sparkles } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { ChatResponse, CitationItem, DocumentItem, api } from "../api";
import { Evidence } from "./Evidence";

export interface ChatTurn {
  question: string;
  response?: ChatResponse;
  error?: string;
}

interface ChatProps {
  documents: DocumentItem[];
  turns: ChatTurn[];
  setTurns: React.Dispatch<React.SetStateAction<ChatTurn[]>>;
  onLastResponse?: (resp: ChatResponse) => void;
}

const DEPARTMENTS = ["", "IT", "HR", "Procurement", "Engineering", "General"];
const SUGGESTIONS = [
  "What is the MFA policy?",
  "How much annual leave do employees get?",
  "What does ERR-429 mean and how should clients retry?",
];

export function Chat({ documents, turns, setTurns, onLastResponse }: ChatProps) {
  const navigate = useNavigate();
  const [question, setQuestion] = useState("");
  const [department, setDepartment] = useState("");
  const [selectedDocId, setSelectedDocId] = useState("");
  const [loading, setLoading] = useState(false);
  const [openEvidenceIdx, setOpenEvidenceIdx] = useState<number | null>(null);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);
  const [chunkError, setChunkError] = useState<string | null>(null);

  const readyDocs = documents.filter((d) => d.status === "ready");

  const submitQuestion = async (qText: string) => {
    const q = qText.trim();
    if (!q || loading) return;

    setLoading(true);
    const idx = turns.length;
    setTurns((prev) => [...prev, { question: q }]);
    setQuestion("");

    try {
      const docIds = selectedDocId ? [selectedDocId] : undefined;
      const resp = await api.chatStream(
        q,
        docIds,
        department || undefined,
        () => {}
      );
      setTurns((prev) => prev.map((t, i) => (i === idx ? { ...t, response: resp } : t)));
      setOpenEvidenceIdx(null);
      setSelectedChunkId(null);
      onLastResponse?.(resp);
    } catch (err: any) {
      setTurns((prev) =>
        prev.map((t, i) => (i === idx ? { ...t, error: err.message || "Query failed" } : t))
      );
    } finally {
      setLoading(false);
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    submitQuestion(question);
  };

  const handleCitationClick = async (turnIdx: number, citation: CitationItem) => {
    setChunkError(null);
    setOpenEvidenceIdx(turnIdx);
    setSelectedChunkId(citation.chunk_id);
    try {
      await api.getChunk(citation.chunk_id);
    } catch {
      setChunkError(`Source chunk ${citation.chunk_id} is no longer available (document may have been deleted).`);
    }
    setTimeout(() => {
      const el = document.getElementById(`evidence-${citation.chunk_id}`);
      el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 60);
  };

  const renderCitedAnswer = (turnIdx: number, answer: string, citations: CitationItem[]) => {
    if (!citations.length) {
      return (
        <p className="text-sm leading-relaxed text-[#edf5ff] whitespace-pre-wrap break-words">
          {answer}
        </p>
      );
    }
    const labelMap = new Map(citations.map((c) => [c.label, c]));
    const parts = answer.split(/(\[[^\]]+\])/g);
    return (
      <p className="text-sm leading-relaxed text-[#edf5ff] whitespace-pre-wrap break-words">
        {parts.map((part, i) => {
          const matched = labelMap.get(part);
          if (matched) {
            return (
              <button
                key={`${part}-${i}`}
                type="button"
                onClick={() => handleCitationClick(turnIdx, matched)}
                className="mx-0.5 my-0.5 inline-flex max-w-full items-center break-all text-left rounded bg-[#a9baff]/15 px-1.5 py-0.5 text-xs font-medium text-[#a9baff] hover:bg-[#a9baff]/25 border border-[#a9baff]/30"
              >
                {part}
              </button>
            );
          }
          return <React.Fragment key={i}>{part}</React.Fragment>;
        })}
      </p>
    );
  };

  return (
    <div className="mx-auto max-w-3xl space-y-5 min-w-0">
      <div className="flex flex-wrap items-center justify-start sm:justify-end gap-2">
        <select
          aria-label="Department Filter"
          value={department}
          onChange={(e) => setDepartment(e.target.value)}
          className="w-full sm:w-auto min-w-0 rounded-lg border border-[#253544] bg-[#101925] px-2.5 py-1.5 text-xs text-[#edf5ff]"
        >
          <option value="">All Departments</option>
          {DEPARTMENTS.filter(Boolean).map((d) => (
            <option key={d} value={d}>
              {d}
            </option>
          ))}
        </select>

        <select
          aria-label="Document Scope"
          value={selectedDocId}
          onChange={(e) => setSelectedDocId(e.target.value)}
          className="w-full sm:w-auto max-w-full min-w-0 rounded-lg border border-[#253544] bg-[#101925] px-2.5 py-1.5 text-xs text-[#edf5ff]"
        >
          <option value="">All Ready Docs ({readyDocs.length})</option>
          {readyDocs.map((d) => (
            <option key={d.document_id} value={d.document_id}>
              {d.document_name}
            </option>
          ))}
        </select>

        {turns.length > 0 && (
          <button
            type="button"
            disabled={loading}
            onClick={() => setTurns([])}
            className="rounded-lg border border-[#253544] bg-[#111b28] px-3 py-1.5 text-xs text-[#9aaec0] hover:text-white disabled:opacity-40"
          >
            New chat
          </button>
        )}
      </div>

      {turns.length === 0 ? (
        <div className="py-10 text-center space-y-2">
          <div className="text-lg text-[#87929b]">Your knowledge, connected.</div>
          <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-[#edf5ff]">
            How can I help today?
          </h1>
          <p className="text-xs text-[#9aaec0]">
            Grounded hybrid retrieval with LangGraph corrective verification.
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {turns.map((turn, idx) => {
            const resp = turn.response;
            const isOpen = openEvidenceIdx === idx;
            return (
              <div key={idx} className="space-y-3">
                <div className="ml-auto max-w-[92%] sm:max-w-[85%] rounded-2xl bg-[#17364b] px-3.5 py-2.5 sm:px-4 sm:py-3 text-sm text-[#edf5ff] break-words">
                  {turn.question}
                </div>

                <div className="rounded-2xl border border-[#253544] bg-[#111c29] p-3 sm:p-4 space-y-3 min-w-0">
                  {!resp && !turn.error && (
                    <div className="text-xs text-[#39b9ed] animate-pulse">
                      Searching your knowledge base…
                    </div>
                  )}

                  {turn.error && (
                    <div className="rounded-lg border border-red-800/60 bg-red-950/40 px-3 py-2 text-xs text-red-300">
                      {turn.error}
                    </div>
                  )}

                  {resp && (
                    <>
                      {resp.abstained ? (
                        <div className="rounded-xl border border-amber-700/50 bg-amber-950/30 p-3 space-y-1">
                          <div className="flex items-center gap-1.5 text-xs font-semibold text-amber-300">
                            <ShieldAlert className="h-4 w-4" />
                            Abstention Guardrail Triggered
                          </div>
                          <p className="text-sm text-[#edf5ff]">{resp.answer}</p>
                          {resp.abstention_reason && (
                            <p className="text-xs text-amber-200/80">
                              Reason: {resp.abstention_reason}
                            </p>
                          )}
                        </div>
                      ) : (
                        <div className="space-y-2">
                          <div className="flex items-center gap-1.5 text-xs font-medium text-[#68d9b2]">
                            <CheckCircle2 className="h-3.5 w-3.5" />
                            Verified Grounded Answer
                          </div>
                          {renderCitedAnswer(idx, resp.answer, resp.citations)}
                        </div>
                      )}

                      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#253544] pt-2.5 text-[11px] text-[#9aaec0]">
                        <div className="flex flex-wrap gap-3">
                          <span>{resp.telemetry.stage_times.total_ms} ms</span>
                          <span>
                            {resp.telemetry.input_tokens !== null
                              ? `${(resp.telemetry.input_tokens || 0) + (resp.telemetry.output_tokens || 0)} tokens`
                              : "tokens unavailable"}
                          </span>
                          <span>
                            {resp.telemetry.cost_usd !== null
                              ? `$${resp.telemetry.cost_usd.toFixed(6)}`
                              : "cost unavailable"}
                          </span>
                          <span>Attempts: {resp.telemetry.attempt_count ?? 1}</span>
                        </div>

                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() => navigate("/retrieval", { state: { response: resp } })}
                            className="text-[#a6dfff] hover:underline"
                          >
                            Inspect retrieval ↗
                          </button>
                          {!resp.abstained && resp.evidence.length > 0 && (
                            <button
                              type="button"
                              onClick={() => setOpenEvidenceIdx(isOpen ? null : idx)}
                              className="inline-flex items-center gap-1 rounded-lg border border-[#253544] bg-[#101722] px-2.5 py-1 text-xs text-[#edf5ff] hover:border-[#4aa8d0]"
                            >
                              {isOpen ? (
                                <>
                                  <ChevronUp className="h-3.5 w-3.5" /> Hide Evidence ({resp.evidence.length})
                                </>
                              ) : (
                                <>
                                  <ChevronDown className="h-3.5 w-3.5" /> Evidence ({resp.evidence.length})
                                </>
                              )}
                            </button>
                          )}
                        </div>
                      </div>

                      {chunkError && (
                        <div className="rounded-lg border border-amber-700/60 bg-amber-950/40 px-3 py-2 text-xs text-amber-200">
                          {chunkError}
                        </div>
                      )}

                      {isOpen && (
                        <Evidence
                          evidence={resp.evidence}
                          stageTimes={resp.telemetry.stage_times}
                          selectedChunkId={selectedChunkId}
                          onSelectChunk={setSelectedChunkId}
                        />
                      )}
                    </>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Layered Concept 03 Composer */}
      <div className="rounded-[23px] bg-gradient-to-br from-[#24434f] to-[#18313c] p-1.5 shadow-[0_12px_50px_#0000004d]">
        <div className="flex items-center gap-1.5 px-3 pb-2 pt-1 text-[11px] text-[#b9d4df]">
          <Sparkles className="h-3 w-3 text-[#39b9ed]" />
          Grounded in your knowledge base
        </div>
        <form
          onSubmit={handleSubmit}
          className="rounded-[18px] border border-white/10 bg-[#0b0d12] px-3.5 py-2.5"
        >
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask about your documents…"
            aria-label="Ask a question"
            className="w-full bg-transparent py-2 text-sm text-[#edf5ff] placeholder-[#9aaec0]/60 focus:outline-none"
          />
          <div className="mt-1 flex items-center justify-between">
            <button
              type="button"
              onClick={() => navigate("/library")}
              className="text-[11px] text-[#a9b8c3] hover:text-white"
            >
              ＋ Import file
            </button>
            <button
              type="submit"
              disabled={!question.trim() || loading}
              aria-label="Send question"
              className="flex h-8 w-8 items-center justify-center rounded-full bg-[#169bd1] text-white hover:bg-[#39b9ed] disabled:opacity-40 transition-colors"
            >
              <ArrowUp className="h-4 w-4" />
            </button>
          </div>
        </form>
      </div>

      {turns.length === 0 && (
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-2">
          {SUGGESTIONS.map((s) => (
            <button
              key={s}
              type="button"
              onClick={() => submitQuestion(s)}
              className="rounded-xl border border-[#253544]/70 bg-[#101722]/60 p-3 text-left text-xs leading-relaxed text-[#d6e8f1] hover:border-[#4aa8d0] hover:bg-[#152a3b]/50 transition-colors"
            >
              {s} <span className="text-[#39b9ed]">↗</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
