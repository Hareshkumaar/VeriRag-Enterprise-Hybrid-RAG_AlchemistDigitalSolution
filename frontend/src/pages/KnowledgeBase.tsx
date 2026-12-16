import { DocumentItem } from "../api";
import { DocumentLibrary } from "../components/DocumentLibrary";

interface KnowledgeBaseProps {
  documents: DocumentItem[];
  onRefresh: () => void;
}

export function KnowledgeBase({ documents, onRefresh }: KnowledgeBaseProps) {
  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight text-[#edf5ff]">Knowledge Base</h1>
        <p className="text-xs text-[#9aaec0]">
          Upload PDF, DOCX, Markdown, or TXT policies and manage indexed chunks.
        </p>
      </div>
      <DocumentLibrary documents={documents} onRefresh={onRefresh} />
    </div>
  );
}
