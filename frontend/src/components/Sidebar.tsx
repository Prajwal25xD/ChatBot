import { useRef, useState } from "react";
import { api, type Conversation, type DocumentInfo, type Health } from "../services/api";

export function Sidebar({ conversations, activeId, documents, health, onSelect, onNew, onDeleteChat, refreshDocuments }: {
  conversations: Conversation[]; activeId?: string; documents: DocumentInfo[]; health: Health | null;
  onSelect: (id: string) => void; onNew: () => void; onDeleteChat: (id: string) => void; refreshDocuments: () => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [note, setNote] = useState("");
  const [dragging, setDragging] = useState(false);

  const upload = async (files: FileList | null) => {
    if (!files) return;
    const notes: string[] = [];
    for (const file of Array.from(files)) {
      try {
        const { outcome } = await api.uploadDocument(file);
        notes.push(`${file.name}: ${outcome === "duplicate" ? "already uploaded" : outcome === "new_version" ? "new version" : "processing"}`);
      } catch (error) { notes.push(`${file.name}: ${(error as Error).message}`); }
    }
    setNote(notes.join(" · "));
    refreshDocuments();
  };
  const act = async (action: () => Promise<unknown>) => {
    try { await action(); } catch (error) { setNote((error as Error).message); }
    refreshDocuments();
  };

  const ok = health?.status === "ok";
  return (
    <aside className="sidebar">
      <h1>Hybrid RAG</h1>
      <p className="note" title={health ? `LLM ${health.llm.model}: ${health.llm.available ? "up" : "down"} · models ${health.models.status}` : ""}>
        <span className={`dot ${health ? (ok ? "dot-ok" : "dot-warn") : "dot-bad"}`} />
        {health ? (ok ? (health.models.status === "ready" ? "All systems ready" : "Loading models…") : "Degraded") : "API unreachable"}
      </p>

      <button className="primary" onClick={onNew}>New chat</button>
      <h3>History</h3>
      <ul className="list">
        {conversations.length === 0 && <li className="note">No conversations yet</li>}
        {conversations.map((c) => (
          <li key={c.id} className={c.id === activeId ? "active" : ""}>
            <button className="link" onClick={() => onSelect(c.id)}>{c.title}</button>
            <button className="icon" title="Delete conversation" onClick={() => onDeleteChat(c.id)}>×</button>
          </li>
        ))}
      </ul>

      <h3>Documents</h3>
      <div className={`drop ${dragging ? "drop-on" : ""}`} onClick={() => input.current?.click()}
        onDragOver={(e) => { e.preventDefault(); setDragging(true); }} onDragLeave={() => setDragging(false)}
        onDrop={(e) => { e.preventDefault(); setDragging(false); void upload(e.dataTransfer.files); }}>
        Drop files or click to upload<br /><span className="note">PDF, DOCX, TXT, CSV, XLSX</span>
        <input ref={input} type="file" multiple hidden accept=".pdf,.docx,.txt,.csv,.xlsx"
          onChange={(e) => { void upload(e.target.files); e.target.value = ""; }} />
      </div>
      {note && <p className="note">{note}</p>}
      <ul className="list docs">
        {documents.map((d) => (
          <li key={d.id}>
            <div className="doc">
              <span title={d.filename}>{d.filename}</span>
              <span className="note">
                <span className={`tag ${d.status === "ready" ? "tag-ok" : d.status === "failed" ? "tag-bad" : "tag-warn"}`}>{d.status}</span>
                {d.version_number && ` v${d.version_number} · ${d.chunk_count} chunks`}{d.page_count ? ` · ${d.page_count} pages` : ""}
              </span>
              {d.error && <span className="note error">{d.error}</span>}
            </div>
            <button className="icon" title="Reprocess" disabled={d.status === "processing"} onClick={() => act(() => api.reprocessDocument(d.id))}>↻</button>
            <button className="icon" title="Delete" onClick={() => { if (confirm(`Delete ${d.filename}?`)) void act(() => api.deleteDocument(d.id)); }}>×</button>
          </li>
        ))}
      </ul>
    </aside>
  );
}
