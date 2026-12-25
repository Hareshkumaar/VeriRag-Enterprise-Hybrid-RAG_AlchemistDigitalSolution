import { useState } from "react";
import { Home, KeyRound } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { HealthResponse, getAdminToken, setAdminToken } from "../api";

interface HeaderProps {
  crumb: string;
  health: HealthResponse | null;
  onTokenSaved: () => void;
}

export function Header({ crumb, health, onTokenSaved }: HeaderProps) {
  const navigate = useNavigate();
  const [showToken, setShowToken] = useState(false);
  const [tokenInput, setTokenInput] = useState(getAdminToken());

  const save = () => {
    setAdminToken(tokenInput.trim());
    setShowToken(false);
    onTokenSaved();
  };

  return (
    <header className="sticky top-0 z-10 border-b border-[#253544]/70 bg-[#0a1019]/80 backdrop-blur-md">
      <div className="flex h-12 sm:h-14 items-center justify-between gap-2 sm:gap-3 px-3 sm:px-6">
        <div className="flex items-center gap-3 min-w-0">
          <span className="text-xs font-medium text-[#9aaec0] truncate">{crumb}</span>
        </div>

        <div className="flex items-center gap-2">
          {health && (
            <span className="hidden sm:inline-flex items-center gap-1.5 rounded-md bg-[#152a3b] px-2.5 py-1 font-mono text-[11px] text-[#9edcff]">
              <span className="h-1.5 w-1.5 rounded-full bg-[#68d9b2]" />
              {health.ready_documents} docs · {health.ready_chunks} chunks
            </span>
          )}
          {health?.admin_protected && (
            <button
              type="button"
              onClick={() => setShowToken((v) => !v)}
              className="inline-flex items-center gap-1 rounded-lg border border-[#253544] bg-[#111b28] px-2.5 py-1 text-xs text-[#edf5ff] hover:border-[#4aa8d0]"
            >
              <KeyRound className="h-3.5 w-3.5 text-[#39b9ed]" />
              Admin
            </button>
          )}
          <button
            type="button"
            onClick={() => navigate("/")}
            title="Landing Page"
            className="inline-flex items-center justify-center rounded-lg border border-[#253544] bg-[#111b28] p-1.5 text-[#9aaec0] hover:border-[#4aa8d0] hover:text-white"
          >
            <Home className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>

      {health?.admin_protected && showToken && (
        <div className="border-t border-[#253544] bg-[#0c121d] px-6 py-2.5">
          <div className="flex max-w-2xl items-center gap-2">
            <input
              type="password"
              value={tokenInput}
              onChange={(e) => setTokenInput(e.target.value)}
              placeholder="Enter X-Admin-Token (stored in sessionStorage only)"
              className="flex-1 rounded-lg border border-[#253544] bg-[#101925] px-3 py-1.5 text-xs text-[#edf5ff]"
            />
            <button
              type="button"
              onClick={save}
              className="rounded-lg bg-[#169bd1] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#39b9ed]"
            >
              Save
            </button>
          </div>
        </div>
      )}
    </header>
  );
}
