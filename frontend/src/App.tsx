import { useCallback, useEffect, useState } from "react";
import { BrowserRouter, Route, Routes, useLocation } from "react-router-dom";
import { ChatResponse, DocumentItem, HealthResponse, api } from "./api";
import { ChatTurn } from "./components/Chat";
import { Header } from "./components/Header";
import { Sidebar } from "./components/Sidebar";
import { AuditObservability } from "./pages/AuditObservability";
import { EvaluationStudio } from "./pages/EvaluationStudio";
import { KnowledgeBase } from "./pages/KnowledgeBase";
import { Landing } from "./pages/Landing";
import { Overview } from "./pages/Overview";
import { Playground } from "./pages/Playground";
import { RetrievalInspector } from "./pages/RetrievalInspector";

const ROUTE_CRUMBS: Record<string, string> = {
  "/chat": "Workspace / AI Playground",
  "/library": "Workspace / Knowledge Base",
  "/workspace": "Workspace / Overview",
  "/retrieval": "Workspace / Retrieval Inspector",
  "/evaluation": "Workspace / Evaluation Studio",
  "/observability": "Workspace / Audit & Observability",
};

function AppShell() {
  const { pathname } = useLocation();
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [turns, setTurns] = useState<ChatTurn[]>(() => {
    try {
      const saved = localStorage.getItem("verirag_chat_turns");
      return saved ? (JSON.parse(saved) as ChatTurn[]) : [];
    } catch {
      return [];
    }
  });
  const [lastResponse, setLastResponse] = useState<ChatResponse | null>(() => {
    try {
      const saved = localStorage.getItem("verirag_chat_turns");
      if (!saved) return null;
      const parsed = JSON.parse(saved) as ChatTurn[];
      const withResp = [...parsed].reverse().find((t) => t.response);
      return withResp?.response || null;
    } catch {
      return null;
    }
  });

  useEffect(() => {
    try {
      localStorage.setItem("verirag_chat_turns", JSON.stringify(turns));
    } catch {
      // ignore storage quota errors
    }
  }, [turns]);

  const refreshData = useCallback(async () => {
    try {
      const [h, d] = await Promise.all([api.health(), api.listDocuments()]);
      setHealth(h);
      setDocuments(d.documents);
    } catch {
      // handled gracefully
    }
  }, []);

  useEffect(() => {
    refreshData();
  }, [refreshData]);

  if (pathname === "/") {
    return <Landing />;
  }

  const crumb = ROUTE_CRUMBS[pathname] || "Workspace";

  return (
    <div className="min-h-screen bg-[#25282b] p-1.5 sm:p-3.5">
      <Sidebar />
      <main className="ml-12 sm:ml-[66px] min-h-[calc(100vh-12px)] sm:min-h-[calc(100vh-28px)] overflow-x-hidden rounded-r-2xl sm:rounded-r-[28px] bg-[radial-gradient(ellipse_at_55%_110%,#124b61_0%,transparent_65%),#0d0e12]">
        <Header crumb={crumb} health={health} onTokenSaved={refreshData} />
        <div className="mx-auto max-w-6xl px-3 py-4 sm:px-6 sm:py-7">
          <Routes>
            <Route
              path="/chat"
              element={
                <Playground
                  documents={documents}
                  turns={turns}
                  setTurns={setTurns}
                  onLastResponse={setLastResponse}
                />
              }
            />
            <Route
              path="/library"
              element={<KnowledgeBase documents={documents} onRefresh={refreshData} />}
            />
            <Route path="/workspace" element={<Overview documents={documents} />} />
            <Route
              path="/retrieval"
              element={<RetrievalInspector lastResponse={lastResponse} />}
            />
            <Route path="/evaluation" element={<EvaluationStudio />} />
            <Route path="/observability" element={<AuditObservability />} />
          </Routes>
        </div>
      </main>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <AppShell />
    </BrowserRouter>
  );
}
