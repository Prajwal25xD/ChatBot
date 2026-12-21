import { useEffect, useState } from "react";
import { api, type ChatAnswer, type Chunk, type EvaluationRun, type RetrievalAttempt } from "../services/api";
import { Issues } from "./Message";

const STAGES: [keyof RetrievalAttempt, string, keyof Chunk, number][] = [
  ["vector_results", "Vector", "vector_score", 3],
  ["keyword_results", "Keyword", "keyword_score", 3],
  ["rrf_results", "RRF", "rrf_score", 4],
  ["reranked_results", "Reranked", "rerank_score", 3],
  ["final_results", "Selected", "rerank_score", 3],
];

function Attempt({ attempt }: { attempt: RetrievalAttempt }) {
  const [stage, setStage] = useState(4);
  const [key, , scoreKey, digits] = STAGES[stage];
  const rows = attempt[key] as Chunk[];
  return (
    <div className="block">
      <strong>{attempt.strategy.replace(/_/g, " ")}</strong>{" "}
      {attempt.selected && <span className="tag tag-ok">used</span>}
      <span className={`tag ${attempt.sufficient ? "" : "tag-warn"}`}>{attempt.sufficient ? "sufficient" : "weak"} · top {attempt.top_score?.toFixed(2) ?? "–"}</span>
      <p className="note">{attempt.query}</p>
      <div className="tabs">
        {STAGES.map(([k, name], i) => (
          <button key={name} className={i === stage ? "tab on" : "tab"} onClick={() => setStage(i)}>
            {name} {(attempt[k] as Chunk[]).length}
          </button>
        ))}
      </div>
      <table>
        <tbody>
          {rows.map((c, i) => (
            <tr key={c.chunk_id}>
              <td>{i + 1}</td>
              <td className="num">{(c[scoreKey] as number | null)?.toFixed(digits) ?? "–"}</td>
              <td><strong>{c.document_name}{c.page_number ? ` p.${c.page_number}` : ""}</strong><br />{c.content}</td>
            </tr>
          ))}
          {rows.length === 0 && <tr><td className="note">No results at this stage</td></tr>}
        </tbody>
      </table>
    </div>
  );
}

function Evaluation() {
  const [runs, setRuns] = useState<EvaluationRun[]>([]);
  const [note, setNote] = useState("");
  const load = () => api.evaluationMetrics().then((r) => setRuns(r.runs)).catch((e: Error) => setNote(e.message));
  useEffect(() => { void load(); }, []);
  const running = runs.some((r) => r.status === "running");
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(load, 5000);
    return () => clearInterval(timer);
  }, [running]);
  const latest = runs.find((r) => r.status === "completed");

  return (
    <section>
      <button className="primary small" disabled={running}
        onClick={() => api.runEvaluation().then(load).catch((e: Error) => setNote(e.message))}>
        {running ? "Evaluation running…" : "Run evaluation"}
      </button>
      {note && <p className="note error">{note}</p>}
      {latest ? Object.entries(latest.metrics).map(([group, values]) =>
        typeof values === "object" && values !== null && (
          <div key={group}>
            <h4>{group}</h4>
            <table><tbody>
              {Object.entries(values).map(([name, value]) => (
                <tr key={name}><td>{name.replace(/_/g, " ")}</td><td className="num">{value === null ? "n/a" : value}</td></tr>
              ))}
            </tbody></table>
          </div>
        )) : <p className="note">No completed run yet. A run takes a few minutes.</p>}
      {latest && <p className="note">{latest.dataset} · {latest.item_count} questions · {new Date(latest.started_at).toLocaleString()}</p>}
    </section>
  );
}

export function DebugPanel({ turn }: { turn: ChatAnswer | null }) {
  const [tab, setTab] = useState<"trace" | "evaluation">("trace");
  const d = turn?.debug;
  const q = d?.query_understanding;
  return (
    <aside className="debug">
      <div className="tabs">
        <button className={tab === "trace" ? "tab on" : "tab"} onClick={() => setTab("trace")}>Pipeline trace</button>
        <button className={tab === "evaluation" ? "tab on" : "tab"} onClick={() => setTab("evaluation")}>Evaluation</button>
      </div>
      {tab === "evaluation" ? <Evaluation /> : !turn || !d ? <p className="note">Ask a question, then click an answer to inspect it.</p> : (
        <>
          <h4>Query</h4>
          <dl>
            <dt>Original</dt><dd>{d.original_query}</dd>
            <dt>Rewritten</dt><dd>{d.rewritten_query}</dd>
            {q && <><dt>Intent</dt><dd>{q.intent} · via {q.method}</dd></>}
            {q && q.keywords.length > 0 && <><dt>Keywords</dt><dd>{q.keywords.join(", ")}</dd></>}
            {q && q.sub_queries.length > 0 && <><dt>Sub-queries</dt><dd>{q.sub_queries.join(" | ")}</dd></>}
          </dl>

          <h4>Retrieval</h4>
          {turn.retrieval.attempts.length === 0 && <p className="note">No retrieval was run.</p>}
          {turn.retrieval.attempts.map((a, i) => <Attempt key={i} attempt={a} />)}
          {d.compression && <p className="note">Context compressed from {d.compression.words_before} to {d.compression.words_after} words.</p>}

          {d.generated_answer && <><h4>Generated answer (first draft)</h4><p className="pre">{d.generated_answer}</p></>}

          {d.validation_report && (
            <>
              <h4>Validation report (first draft)</h4>
              <span className={`tag ${d.validation_report.passed ? "tag-ok" : "tag-bad"}`}>{d.validation_report.passed ? "passed" : "failed"}</span>
              <table><tbody>
                {Object.entries(d.validation_report.scores).map(([k, v]) => (
                  <tr key={k}><td>{k.replace(/_/g, " ")}</td><td className="num">{v ?? "n/a"}</td></tr>
                ))}
              </tbody></table>
              <h4>Detected errors</h4>
              {d.detected_errors?.length ? <Issues issues={d.detected_errors} /> : <p className="note">None</p>}
            </>
          )}
          {d.corrected_answer && <><h4>Corrected answer</h4><p className="pre">{d.corrected_answer}</p></>}

          <h4>Timings (ms)</h4>
          <table><tbody>
            {Object.entries(turn.timings_ms).map(([k, v]) => <tr key={k}><td>{k.replace(/_ms$/, "").replace(/_/g, " ")}</td><td className="num">{Math.round(v)}</td></tr>)}
          </tbody></table>
          {d.models && <><h4>Models</h4><dl>{Object.entries(d.models).map(([k, v]) => <span key={k}><dt>{k.replace(/_/g, " ")}</dt><dd>{v ?? "off"}</dd></span>)}</dl></>}
        </>
      )}
    </aside>
  );
}
