import { motion } from "motion/react";
import { ArrowRight, ArrowUpRight, Diamond } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";

export function Landing() {
  const navigate = useNavigate();

  return (
    <div className="min-h-screen bg-[radial-gradient(ellipse_at_75%_65%,#123849_0%,transparent_45%),#090b10] px-5 sm:px-14 pb-10 text-[#edf5ff]">
      <nav className="mx-auto flex h-20 max-w-6xl items-center gap-7">
        <strong className="flex items-center gap-2 text-xl font-bold tracking-tight">
          <Diamond className="h-5 w-5 text-[#65c9ef]" />
          VeriRag
        </strong>
        <div className="flex-1" />
        <Link to="/library" className="hidden sm:inline text-xs text-[#a9bacb] hover:text-white">
          Knowledge
        </Link>
        <Link to="/workspace" className="hidden sm:inline text-xs text-[#a9bacb] hover:text-white">
          Workspace
        </Link>
        <button
          type="button"
          onClick={() => navigate("/chat")}
          className="inline-flex items-center gap-1.5 rounded-full bg-[#1598cf] px-5 py-2.5 text-xs font-medium text-white hover:bg-[#39b9ed] transition-colors"
        >
          Launch workspace
          <ArrowUpRight className="h-3.5 w-3.5" />
        </button>
      </nav>

      <motion.section
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.45 }}
        className="mx-auto flex max-w-3xl flex-col items-center pt-14 pb-10 text-center"
      >
        <div className="mb-4 inline-flex items-center gap-2 rounded-full border border-[#284253] bg-[#10202c] px-3.5 py-1 text-[11px] uppercase tracking-[0.12em] text-[#8edcff]">
          Evidence first
        </div>
        <h1 className="text-4xl sm:text-6xl font-bold leading-[1.04] tracking-tight">
          Your documents.
          <br />
          <em className="not-italic text-[#65c9ef]">One conversation.</em>
        </h1>
        <p className="mt-5 max-w-lg text-sm sm:text-base text-[#a2b0bd] leading-relaxed">
          Ask questions in natural language. Inspect hybrid retrieval and verifiable citations. Know
          when the evidence is insufficient.
        </p>

        <div className="mt-7 flex flex-wrap justify-center gap-3">
          <button
            type="button"
            onClick={() => navigate("/chat")}
            className="inline-flex items-center gap-2 rounded-full bg-[#1598cf] px-6 py-3 text-sm font-medium text-white hover:bg-[#39b9ed] transition-colors"
          >
            Start asking
            <ArrowRight className="h-4 w-4" />
          </button>
          <button
            type="button"
            onClick={() => navigate("/retrieval")}
            className="inline-flex items-center gap-2 rounded-full border border-[#315263] bg-transparent px-6 py-3 text-sm font-medium text-[#edf5ff] hover:border-[#65c9ef] transition-colors"
          >
            Explore retrieval
            <ArrowUpRight className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-10 w-full max-w-xl rounded-2xl border border-[#315263] bg-gradient-to-br from-[#17252f] to-[#0d1118] p-6 text-left shadow-[0_30px_90px_#00000080]">
          <small className="text-[11px] tracking-wider text-[#9aaec0]">
            VERIRAG / HYBRID + CORRECTIVE LANGGRAPH
          </small>
          <div className="my-4 rounded-xl bg-[#233b4a] p-3.5 text-sm text-[#edf5ff]">
            Which MFA methods are permitted under the IT Security Policy?
          </div>
          <div className="text-sm leading-relaxed text-[#e5eff6]">
            Hardware FIDO2 security keys or approved TOTP authenticator apps are required; SMS-based
            OTP is prohibited{" "}
            <span className="rounded bg-[#a9baff]/15 px-1.5 py-0.5 text-xs text-[#a9baff]">
              [IT_Security_Policy.pdf, Page 1]
            </span>
            .
          </div>
          <div className="mt-4 border-t border-white/10 pt-3 text-xs text-[#77d5f5]">
            RRF Fusion + MiniLM Rerank · Grounded Verifier Passed
          </div>
        </div>
      </motion.section>

      <div className="mx-auto mt-6 flex max-w-5xl flex-wrap justify-between gap-4 border-t border-white/10 pt-6 text-xs text-[#9cabb7]">
        <b className="font-medium text-[#e0edf5]">Hybrid BM25 + ChromaDB + RRF</b>
        <b className="font-medium text-[#e0edf5]">LangGraph Corrective Verification</b>
        <b className="font-medium text-[#e0edf5]">15 DeepEval Benchmark Cases</b>
        <b className="font-medium text-[#e0edf5]">Cost & Stage Latency Audit</b>
      </div>
    </div>
  );
}
