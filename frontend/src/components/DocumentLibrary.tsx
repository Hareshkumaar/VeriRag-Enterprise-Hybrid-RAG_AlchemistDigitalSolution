import React, { useState } from "react";
import { FileUp, Trash2, RefreshCw, Database, Eye, X } from "lucide-react";
import { DocumentItem, api } from "../api";

interface DocumentLibraryProps {
  documents: DocumentItem[];
  onRefresh: () => void;
}

const DEPARTMENTS = ["General", "IT", "HR", "Procurement", "Engineering"];

export function DocumentLibrary({ documents, onRefresh }: DocumentLibraryProps) {
  const [file, setFile] = useState<File | null>(null);
  const [department, setDepartment] = useState("IT");
  const [filterDept, setFilterDept] = useState("");
  const [uploading, setUploading] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [previewChunk, setPreviewChunk] = useState<{
    document_name: string;
    source_locator: string;
    text: string;
  } | null>(null);

  const uploadFile = async (targetFile: File) => {
    setUploading(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.uploadDocument(targetFile, department);
      setNotice(
        res.duplicate
          ? `Duplicate content detected: mapped to ${res.document_name} (${res.chunk_count} chunks).`
          : `Indexed ${res.document_name} (${res.chunk_count} chunks).`
      );
      setFile(null);
      onRefresh();
    } catch (err: any) {
      setError(err.message || "Upload failed");
    } finally {
      setUploading(false);
    }
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    await uploadFile(file);
  };

  const handlePreview = async (docId: string) => {
    setError(null);
    try {
      const chunk = await api.getChunk(`${docId}_c0000`);
      setPreviewChunk({
        document_name: chunk.document_name,
        source_locator: chunk.source_locator,
        text: chunk.text,
      });
    } catch (err: any) {
      setError(err.message || "Preview unavailable for this document.");
    }
  };

  const handleDelete = async (docId: string, docName: string) => {
    setDeletingId(docId);
    setError(null);
    setNotice(null);
    try {
      await api.deleteDocument(docId);
      setNotice(`Removed ${docName} from SQLite, ChromaDB, and BM25.`);
      onRefresh();
    } catch (err: any) {
      setError(err.message || "Delete failed");
    } finally {
      setDeletingId(null);
    }
  };

  const filtered = filterDept
    ? documents.filter((d) => d.department === filterDept)
    : documents;

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-[#253544] bg-[#111b28] p-5">
        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <FileUp className="h-4 w-4 text-[#39b9ed]" />
            <h2 className="text-sm font-semibold text-[#edf5ff]">Upload Enterprise Document</h2>
          </div>
          <span className="text-xs text-[#9aaec0]">PDF, DOCX, MD, TXT · max 20 MB</span>
        </div>

        <form onSubmit={handleUpload} className="space-y-3">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragActive(false);
              const dropped = e.dataTransfer.files?.[0];
              if (dropped) {
                setFile(dropped);
              }
            }}
            className={`rounded-xl border border-dashed p-5 text-center transition-colors ${
              dragActive
                ? "border-[#39b9ed] bg-[#153b52]/40"
                : "border-[#397895] bg-[#102433]/70"
            }`}
          >
            <div className="text-xs font-medium text-[#edf5ff]">
              {file ? `Selected: ${file.name}` : "Drop PDF, DOCX, MD, or TXT here or browse below"}
            </div>
          </div>

          <div className="flex flex-wrap items-end gap-3">
          <div className="w-full sm:flex-1 sm:min-w-[220px] min-w-0">
            <label className="block text-xs text-[#9aaec0] mb-1" htmlFor="doc-file">
              Document File
            </label>
            <input
              id="doc-file"
              type="file"
              accept=".pdf,.docx,.md,.txt"
              onChange={(e) => setFile(e.target.files?.[0] || null)}
              className="block w-full rounded-lg border border-[#253544] bg-[#101925] px-3 py-1.5 text-xs text-[#edf5ff] file:mr-3 file:rounded file:border-0 file:bg-[#152a3b] file:px-2.5 file:py-1 file:text-xs file:text-[#9edcff]"
            />
          </div>

          <div className="w-full sm:w-40">
            <label className="block text-xs text-[#9aaec0] mb-1" htmlFor="doc-dept">
              Department
            </label>
            <select
              id="doc-dept"
              value={department}
              onChange={(e) => setDepartment(e.target.value)}
              className="w-full rounded-lg border border-[#253544] bg-[#101925] px-2.5 py-2 text-xs text-[#edf5ff]"
            >
              {DEPARTMENTS.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>

          <button
            type="submit"
            disabled={!file || uploading}
            className="w-full sm:w-auto rounded-lg bg-gradient-to-r from-[#1478ae] to-[#39b9ed] px-4 py-2 text-xs font-medium text-white hover:brightness-110 disabled:opacity-40 transition-all"
          >
            {uploading ? "Indexing..." : "Upload & Index"}
          </button>
          </div>
        </form>

        {error && (
          <div className="mt-3 rounded-lg border border-red-800/60 bg-red-950/40 px-3 py-2 text-xs text-red-300">
            {error}
          </div>
        )}
        {notice && (
          <div className="mt-3 rounded-lg border border-[#2c718c] bg-[#123343] px-3 py-2 text-xs text-[#76e4ff]">
            {notice}
          </div>
        )}
      </div>

      <div className="rounded-xl border border-[#253544] bg-[#111b28] p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2">
            <Database className="h-4 w-4 text-[#a9baff]" />
            <h2 className="text-sm font-semibold text-[#edf5ff]">
              Indexed Documents ({filtered.length})
            </h2>
          </div>

          <div className="flex items-center gap-2">
            <select
              aria-label="Filter library by department"
              value={filterDept}
              onChange={(e) => setFilterDept(e.target.value)}
              className="rounded-lg border border-[#253544] bg-[#101925] px-2.5 py-1.5 text-xs text-[#edf5ff]"
            >
              <option value="">All Departments</option>
              {DEPARTMENTS.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={onRefresh}
              className="inline-flex items-center gap-1 rounded-lg border border-[#253544] bg-[#101925] px-2.5 py-1.5 text-xs text-[#edf5ff] hover:border-[#4aa8d0]"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Refresh
            </button>
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="py-8 text-center text-xs text-[#9aaec0]">
            No documents indexed yet. Upload PDF, DOCX, MD, or TXT files above.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[#253544] text-[#9aaec0]">
                <tr>
                  <th className="py-2.5 pr-3">Document</th>
                  <th className="py-2.5 pr-3">Department</th>
                  <th className="py-2.5 pr-3">Status</th>
                  <th className="py-2.5 pr-3">Chunks</th>
                  <th className="py-2.5 pr-3">Size</th>
                  <th className="py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#253544]/60">
                {filtered.map((doc) => (
                  <tr key={doc.document_id} className="hover:bg-[#152a3b]/40">
                    <td className="py-2.5 pr-3">
                      <div className="font-medium text-[#edf5ff]">{doc.document_name}</div>
                      <div className="text-[11px] text-[#9aaec0] font-mono">{doc.document_id}</div>
                    </td>
                    <td className="py-2.5 pr-3">
                      <span className="rounded bg-[#152a3b] px-2 py-0.5 text-[11px] text-[#9edcff]">
                        {doc.department}
                      </span>
                    </td>
                    <td className="py-2.5 pr-3">
                      <span
                        className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                          doc.status === "ready"
                            ? "bg-[#68d9b2]/15 text-[#68d9b2]"
                            : doc.status === "failed"
                            ? "bg-red-500/20 text-red-300"
                            : "bg-amber-500/20 text-amber-300"
                        }`}
                      >
                        {doc.status}
                      </span>
                    </td>
                    <td className="py-2.5 pr-3 font-mono text-[#edf5ff]">{doc.chunk_count}</td>
                    <td className="py-2.5 pr-3 text-[#9aaec0]">
                      {(doc.file_size_bytes / 1024).toFixed(1)} KB
                    </td>
                    <td className="py-2.5 text-right space-x-1.5">
                      {doc.status === "ready" && (
                        <button
                          type="button"
                          onClick={() => handlePreview(doc.document_id)}
                          aria-label={`Preview ${doc.document_name}`}
                          className="inline-flex items-center gap-1 rounded border border-[#253544] px-2 py-1 text-[11px] text-[#9edcff] hover:border-[#4aa8d0]"
                        >
                          <Eye className="h-3 w-3" />
                          Preview
                        </button>
                      )}
                      <button
                        type="button"
                        disabled={deletingId === doc.document_id}
                        onClick={() => handleDelete(doc.document_id, doc.document_name)}
                        aria-label={`Delete ${doc.document_name}`}
                        className="inline-flex items-center gap-1 rounded border border-[#253544] px-2 py-1 text-[11px] text-red-300 hover:bg-red-950/50 disabled:opacity-40"
                      >
                        <Trash2 className="h-3 w-3" />
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      {previewChunk && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="w-full max-w-2xl rounded-2xl border border-[#253544] bg-[#101722] p-5 space-y-3">
            <div className="flex items-center justify-between border-b border-[#253544] pb-2">
              <div>
                <div className="text-sm font-semibold text-[#edf5ff]">
                  {previewChunk.document_name}
                </div>
                <div className="text-[11px] text-[#9aaec0]">
                  First extracted chunk · {previewChunk.source_locator}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setPreviewChunk(null)}
                aria-label="Close preview"
                className="rounded-lg border border-[#253544] p-1 text-[#9aaec0] hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <pre className="max-h-80 overflow-y-auto whitespace-pre-wrap rounded-xl bg-[#0b0d12] p-4 font-sans text-xs leading-relaxed text-[#edf5ff]/90 border border-[#253544]">
              {previewChunk.text}
            </pre>
          </div>
        </div>
      )}
    </div>
  );
}
