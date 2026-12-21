import { useCallback, useEffect, useRef, useState } from "react";
import { DebugPanel } from "../components/DebugPanel";
import { Message } from "../components/Message";
import { Sidebar } from "../components/Sidebar";
import { api, type ChatAnswer, type Conversation, type DocumentInfo, type Health } from "../services/api";

export function ChatPage() {
  const [turns, setTurns] = useState<ChatAnswer[]>([]);
  const [conversationId, setConversationId] = useState<string>();
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [documents, setDocuments] = useState<DocumentInfo[]>([]);
  const [health, setHealth] = useState<Health | null>(null);
  const [selected, setSelected] = useState<number | null>(null);
  const [debug, setDebug] = useState(false);
  const [pending, setPending] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [draft, setDraft] = useState("");
  const bottom = useRef<HTMLDivElement>(null);

  const refreshDocuments = useCallback(() => { api.listDocuments().then(setDocuments).catch(() => undefined); }, []);
  const refreshChats = useCallback(() => { api.listConversations().then(setConversations).catch(() => undefined); }, []);
  const refreshHealth = useCallback(() => { api.health().then(setHealth).catch(() => setHealth(null)); }, []);

  useEffect(() => { refreshDocuments(); refreshChats(); refreshHealth(); }, [refreshDocuments, refreshChats, refreshHealth]);

  // Poll while something is still loading or processing.
  const busy = documents.some((d) => d.status === "processing" || d.status === "pending");
  const warming = !health || health.models.status === "loading";
  useEffect(() => {
    if (!busy && !warming) return;
    const timer = setInterval(() => { if (busy) refreshDocuments(); if (warming) refreshHealth(); }, 2500);
    return () => clearInterval(timer);
  }, [busy, warming, refreshDocuments, refreshHealth]);

  useEffect(() => { bottom.current?.scrollIntoView({ behavior: "smooth" }); }, [turns.length, pending]);

  const ask = async () => {
    const question = draft.trim();
    if (!question || pending) return;
    setDraft(""); setError(""); setPending(question);
    try {
      const answer = await api.chat(question, conversationId);
      setConversationId(answer.conversation_id);
      setTurns((all) => { setSelected(all.length); return [...all, answer]; });
      refreshChats();
    } catch (e) {
      setError((e as Error).message); setDraft(question);
    } finally { setPending(null); }
  };

  const open = async (id: string) => {
    try { setTurns(await api.getConversation(id)); setConversationId(id); setSelected(null); setError(""); }
    catch (e) { setError((e as Error).message); }
  };
  const reset = () => { setTurns([]); setConversationId(undefined); setSelected(null); setError(""); };

  return (
    <div className={`layout ${debug ? "with-debug" : ""}`}>
      <Sidebar conversations={conversations} activeId={conversationId} documents={documents} health={health}
        onSelect={open} onNew={reset} refreshDocuments={refreshDocuments}
        onDeleteChat={async (id) => { await api.deleteConversation(id).catch(() => undefined); if (id === conversationId) reset(); refreshChats(); }} />

      <main className="chat">
        <header className="chat-head">
          <span>{conversations.find((c) => c.id === conversationId)?.title ?? "New conversation"}</span>
          <button className="ghost" onClick={() => setDebug(!debug)}>{debug ? "Hide" : "Show"} developer panel</button>
        </header>

        <div className="turns">
          {turns.length === 0 && !pending && (
            <div className="empty">
              <h2>Ask your documents</h2>
              <p>Upload documents on the left, then ask a question. Every answer is checked claim by claim against the
                sources before you see it. If it cannot be verified, you are told so.</p>
              {documents.length === 0 && <p className="note">No documents yet. Sample files are in <code>evaluation/sample_docs</code>.</p>}
            </div>
          )}
          {turns.map((turn, i) => (
            <Message key={turn.message_id ?? i} turn={turn} index={i} selected={debug && selected === i} onSelect={() => setSelected(i)} />
          ))}
          {pending && (
            <article className="turn">
              <div className="question">{pending}</div>
              <div className="answer working">Retrieving, generating and verifying…</div>
            </article>
          )}
          <div ref={bottom} />
        </div>

        {error && <p className="callout warn">{error}</p>}
        <form className="composer" onSubmit={(e) => { e.preventDefault(); void ask(); }}>
          <textarea value={draft} rows={2} maxLength={2000} placeholder="Ask a question about your documents"
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void ask(); } }} />
          <button className="primary" disabled={!draft.trim() || !!pending}>Ask</button>
        </form>
      </main>

      {debug && <DebugPanel turn={selected !== null ? turns[selected] ?? null : turns[turns.length - 1] ?? null} />}
    </div>
  );
}
