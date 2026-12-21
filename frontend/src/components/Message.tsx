import { useState } from "react";
import { API_URL, api, type ChatAnswer, type Issue } from "../services/api";
import { ChunkScores, ConfidenceMeter, StatusBadge } from "./Scores";

export const label = (type: string) => type.replace(/_/g, " ");

export function Issues({ issues }: { issues: Issue[] }) {
  return (
    <ul className="issues">
      {issues.map((issue, i) => (
        <li key={i}>
          <span className={`tag ${issue.severity === "blocking" ? "tag-bad" : "tag-warn"}`}>{label(issue.type)}</span>
          {issue.message}
        </li>
      ))}
    </ul>
  );
}

function AnswerText({ text, id, valid }: { text: string; id: string; valid: Set<number> }) {
  return (
    <div className="answer-text">
      {text.split(/(\[\d+(?:\s*[,;]\s*\d+)*\])/g).map((part, i) =>
        !/^\[\d/.test(part) ? <span key={i}>{part}</span> :
          part.slice(1, -1).split(/[,;]/).map((raw) => {
            const n = parseInt(raw, 10);
            return valid.has(n)
              ? <a key={`${i}-${n}`} className="cite" href={`#cite-${id}-${n}`}>{n}</a>
              : <span key={`${i}-${n}`} className="cite cite-dead">{n}</span>;
          }))}
    </div>
  );
}

function Feedback({ turn }: { turn: ChatAnswer }) {
  const [rating, setRating] = useState(turn.feedback ?? null);
  const [open, setOpen] = useState(false);
  const [reason, setReason] = useState("");
  const [fix, setFix] = useState("");
  const [note, setNote] = useState("");
  const id = turn.message_id;
  if (!id) return null;

  const send = async (value: "positive" | "negative", details = false) => {
    try {
      await api.feedback(id, value, details ? reason : undefined, details ? fix : undefined);
      setRating(value);
      if (details) { setOpen(false); setNote("Thanks. Your report is stored for review."); }
    } catch (error) { setNote((error as Error).message); }
  };

  return (
    <div className="feedback">
      <button className={`ghost ${rating === "positive" ? "on-ok" : ""}`} onClick={() => send("positive")}>Helpful</button>
      <button className={`ghost ${rating === "negative" ? "on-bad" : ""}`}
        onClick={() => { setOpen(!open); void send("negative"); }}>Report a problem</button>
      {note && <span className="note">{note}</span>}
      {open && (
        <form className="feedback-form" onSubmit={(e) => { e.preventDefault(); void send("negative", true); }}>
          <input value={reason} onChange={(e) => setReason(e.target.value)} maxLength={2000} placeholder="What is wrong?" />
          <textarea value={fix} onChange={(e) => setFix(e.target.value)} maxLength={5000} rows={2} placeholder="Suggested correction (optional)" />
          <p className="note">Reports are reviewed by a person. They never change documents or answers automatically.</p>
          <button className="primary small">Send report</button>
        </form>
      )}
    </div>
  );
}

export function Message({ turn, index, selected, onSelect }: {
  turn: ChatAnswer; index: number; selected: boolean; onSelect: () => void;
}) {
  const id = turn.message_id ?? `m${index}`;
  const { validation, correction, retrieval } = turn;
  const factual = validation.claims.filter((c) => c.is_factual);
  const supported = factual.filter((c) => c.verdict === "supported").length;

  return (
    <article className={`turn ${selected ? "turn-selected" : ""}`} onClick={onSelect}>
      <div className="question">{turn.question}</div>
      <div className="answer">
        <header className="answer-head">
          <StatusBadge status={turn.status} attempts={turn.status === "corrected" ? correction.attempts : 0} />
          <ConfidenceMeter confidence={turn.confidence} />
        </header>
        <AnswerText text={turn.answer} id={id} valid={new Set(turn.citations.map((c) => c.source))} />

        {validation.conflicts.length > 0 && (
          <div className="callout warn">
            <strong>The source documents disagree.</strong>
            {validation.conflicts.map((c, i) => (
              <p key={i}>
                <em>{c.source_a.document}</em> (uploaded {c.source_a.uploaded}) and <em>{c.source_b.document}</em> (uploaded{" "}
                {c.source_b.uploaded}) differ. Most recent upload: <em>{c.more_recent_upload}</em>.
              </p>
            ))}
          </div>
        )}
        {validation.warnings.length > 0 && <div className="callout"><Issues issues={validation.warnings} /></div>}
        {turn.status === "insufficient_evidence" && validation.errors.length > 0 && (
          <div className="callout warn"><strong>Why no answer is shown</strong><Issues issues={validation.errors} /></div>
        )}

        {turn.citations.length > 0 && (
          <section className="citations">
            <h4>Sources</h4>
            {turn.citations.map((c) => (
              <div className="citation" key={c.source} id={`cite-${id}-${c.source}`}>
                <span className="cite">{c.source}</span>
                <div>
                  <a href={`${API_URL}${c.url}`} target="_blank" rel="noreferrer">{c.document_name}</a>
                  {c.page_number && ` · page ${c.page_number}`}{c.section_heading && ` · ${c.section_heading}`}
                  <blockquote>{c.excerpt}</blockquote>
                  <code className="note">chunk {c.chunk_id.slice(0, 8)}</code>
                </div>
              </div>
            ))}
          </section>
        )}

        {retrieval.context.length > 0 && (
          <details className="panel">
            <summary>Retrieved context <span className="count">{retrieval.context.length}</span></summary>
            {retrieval.context.map((chunk) => (
              <div className="block" key={chunk.chunk_id}>
                <div><span className="cite">{chunk.source}</span> <strong>{chunk.document_name}</strong>
                  {chunk.page_number && ` · page ${chunk.page_number}`}{chunk.section_heading && ` · ${chunk.section_heading}`}</div>
                <ChunkScores chunk={chunk} />
                <p className="pre">{chunk.content}</p>
              </div>
            ))}
          </details>
        )}

        {factual.length > 0 && (
          <details className="panel">
            <summary>Claim checks <span className="count">{supported}/{factual.length} supported</span></summary>
            {factual.map((claim) => (
              <div className="block" key={claim.index}>
                <span className={`tag ${claim.verdict === "supported" ? "tag-ok" : "tag-bad"}`}>{claim.verdict}</span> {claim.text}
                <p className="note">
                  entailment {claim.entailment.toFixed(2)} · contradiction {claim.contradiction.toFixed(2)}
                  {claim.method && ` · matched by ${claim.method}`} · citation {claim.citation_status}
                </p>
                {claim.evidence && <blockquote>{claim.evidence}</blockquote>}
              </div>
            ))}
          </details>
        )}

        {correction.attempts > 0 && (
          <details className="panel" open={turn.status === "corrected"}>
            <summary>Auto-correction <span className="count">{correction.attempts} attempt{correction.attempts > 1 ? "s" : ""}</span></summary>
            {correction.history.map((a) => (
              <div className="block" key={a.attempt}>
                <strong>{a.attempt === 0 ? "First draft" : `Correction ${a.attempt}`}</strong>{" "}
                <span className={`tag ${a.passed ? "tag-ok" : "tag-bad"}`}>{a.passed ? "passed" : "failed"}</span>
                {a.actions.map((x) => <span className="tag" key={x}>{label(x)}</span>)}
                <p className="pre">{a.answer}</p>
                {a.errors.length > 0 && <Issues issues={a.errors} />}
              </div>
            ))}
          </details>
        )}
        <Feedback turn={turn} />
      </div>
    </article>
  );
}
