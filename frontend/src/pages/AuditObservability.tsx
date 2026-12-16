import { ArrowLeft } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { Observability } from "../components/Observability";

export function AuditObservability() {
  const navigate = useNavigate();

  return (
    <div className="space-y-4">
      <button
        type="button"
        onClick={() => navigate("/workspace")}
        className="inline-flex items-center gap-1.5 text-xs text-[#9aaec0] hover:text-white"
      >
        <ArrowLeft className="h-3.5 w-3.5" /> Workspace
      </button>
      <Observability />
    </div>
  );
}
