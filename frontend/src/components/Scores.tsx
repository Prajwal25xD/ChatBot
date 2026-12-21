import type { AnswerStatus, Chunk, Confidence } from "../services/api";

export function ScoreBar({ label, value, max = 1, digits = 2 }: {
  label: string; value: number | null | undefined; max?: number; digits?: number;
}) {
  const has = value !== null && value !== undefined;
  const width = has ? Math.max(0, Math.min(1, value / max)) * 100 : 0;
  return (
    <div className="score">
      <span className="score-label">{label}</span>
      <span className="score-track"><span className="score-fill" style={{ width: `${width}%` }} /></span>
      <span className="score-value">{has ? value.toFixed(digits) : "–"}</span>
    </div>
  );
}

export function ChunkScores({ chunk }: { chunk: Chunk }) {
  return (
    <div className="scores">
      <ScoreBar label="Rerank" value={chunk.rerank_score} />
      <ScoreBar label="Vector" value={chunk.vector_score} />
      <ScoreBar label="Keyword" value={chunk.keyword_score} max={Math.max(1, chunk.keyword_score ?? 0)} />
      <ScoreBar label="RRF" value={chunk.rrf_score} max={2 / 61} digits={4} />
    </div>
  );
}

const STATUS: Record<AnswerStatus, [string, string]> = {
  verified: ["Verified", "ok"],
  corrected: ["Auto-corrected", "fixed"],
  insufficient_evidence: ["Insufficient evidence", "warn"],
  no_retrieval: ["No lookup needed", "neutral"],
  error: ["Error", "bad"],
};

export function StatusBadge({ status, attempts }: { status: AnswerStatus; attempts: number }) {
  const [text, tone] = STATUS[status] ?? STATUS.error;
  return (
    <span className={`badge tone-${tone}`}>
      <span className="dot" />{text}{attempts > 0 && ` · ${attempts} correction${attempts > 1 ? "s" : ""}`}
    </span>
  );
}

export function ConfidenceMeter({ confidence }: { confidence: Confidence }) {
  if (confidence.score === null) return null;
  const percent = Math.round(confidence.score * 100);
  return (
    <details className="confidence">
      <summary title="Computed from retrieval and verification scores, not the model's own opinion">
        Confidence
        <span className="meter"><span className={`meter-fill level-${confidence.label}`} style={{ width: `${percent}%` }} /></span>
        {percent}% · {confidence.label}
      </summary>
      <div className="confidence-detail">
        {Object.entries(confidence.components).map(([k, v]) => <ScoreBar key={k} label={k.replace(/_/g, " ")} value={v} />)}
        {confidence.caps.map((cap) => <p key={cap} className="note">{cap}</p>)}
        <p className="note">Heuristic from measured evidence, not a calibrated probability.</p>
      </div>
    </details>
  );
}
