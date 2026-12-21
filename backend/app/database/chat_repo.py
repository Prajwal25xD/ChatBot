"""SQL for conversations, messages, logs, feedback and evaluation records."""
from __future__ import annotations

from typing import Any

from psycopg import Connection
from psycopg.types.json import Jsonb


# ---------------------------------------------------------------- conversations
def create_conversation(conn: Connection, owner_id: str, title: str) -> dict:
    return conn.execute(
        "INSERT INTO conversations (owner_id, title) VALUES (%s, %s) RETURNING *",
        (owner_id, title[:120]),
    ).fetchone()


def get_conversation(conn: Connection, conversation_id: str, owner_id: str) -> dict | None:
    return conn.execute(
        "SELECT * FROM conversations WHERE id = %s AND owner_id = %s", (conversation_id, owner_id)
    ).fetchone()


def list_conversations(conn: Connection, owner_id: str, limit: int = 50) -> list[dict]:
    return conn.execute(
        """
        SELECT c.id, c.title, c.created_at, c.updated_at,
               (SELECT count(*) FROM chat_messages m WHERE m.conversation_id = c.id) AS message_count
        FROM conversations c WHERE c.owner_id = %s ORDER BY c.updated_at DESC LIMIT %s
        """,
        (owner_id, limit),
    ).fetchall()


def delete_conversation(conn: Connection, conversation_id: str, owner_id: str) -> bool:
    cur = conn.execute(
        "DELETE FROM conversations WHERE id = %s AND owner_id = %s", (conversation_id, owner_id)
    )
    return cur.rowcount > 0


def add_message(conn: Connection, conversation_id: str, role: str, content: str, *,
                rewritten_query: str | None = None, answer_status: str | None = None,
                confidence: float | None = None, correction_attempts: int = 0,
                citations: list | None = None, details: dict | None = None) -> dict:
    row = conn.execute(
        """
        INSERT INTO chat_messages (conversation_id, role, content, rewritten_query, answer_status,
                                   confidence, correction_attempts, citations, details)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id, created_at
        """,
        (conversation_id, role, content, rewritten_query, answer_status, confidence,
         correction_attempts, Jsonb(citations or []), Jsonb(details or {})),
    ).fetchone()
    conn.execute("UPDATE conversations SET updated_at = now() WHERE id = %s", (conversation_id,))
    return row


def list_messages(conn: Connection, conversation_id: str, with_details: bool = True) -> list[dict]:
    columns = "m.*" if with_details else "m.id, m.role, m.content, m.created_at"
    return conn.execute(
        f"""
        SELECT {columns},
               (SELECT f.rating FROM user_feedback f WHERE f.message_id = m.id LIMIT 1) AS feedback
        FROM chat_messages m WHERE m.conversation_id = %s ORDER BY m.created_at, m.role DESC
        """,
        (conversation_id,),
    ).fetchall()


def recent_history(conn: Connection, conversation_id: str, turns: int) -> list[dict]:
    rows = conn.execute(
        """
        SELECT role, content FROM chat_messages WHERE conversation_id = %s
        ORDER BY created_at DESC, role LIMIT %s
        """,
        (conversation_id, turns * 2),
    ).fetchall()
    return list(reversed(rows))


def message_owner(conn: Connection, message_id: str) -> str | None:
    row = conn.execute(
        """
        SELECT c.owner_id FROM chat_messages m JOIN conversations c ON c.id = m.conversation_id
        WHERE m.id = %s AND m.role = 'assistant'
        """,
        (message_id,),
    ).fetchone()
    return row["owner_id"] if row else None


# ------------------------------------------------------------------------- logs
def log_retrieval(conn: Connection, message_id: str | None, **f: Any) -> None:
    conn.execute(
        """
        INSERT INTO retrieval_logs (message_id, query_chars, strategy, attempts, vector_count,
            keyword_count, fused_count, reranked_count, top_score, sufficient, timings_ms, results)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (message_id, f["query_chars"], f["strategy"], f["attempts"], f["vector_count"],
         f["keyword_count"], f["fused_count"], f["reranked_count"], f["top_score"], f["sufficient"],
         Jsonb(f["timings_ms"]), Jsonb(f["results"])),
    )


def log_validation(conn: Connection, message_id: str | None, attempt: int, passed: bool,
                   scores: dict, errors: list, claim_count: int, supported_count: int,
                   validation_ms: int) -> None:
    conn.execute(
        """
        INSERT INTO answer_validation_logs (message_id, attempt, passed, scores, errors,
            claim_count, supported_count, validation_ms)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (message_id, attempt, passed, Jsonb(scores), Jsonb(errors), claim_count, supported_count,
         validation_ms),
    )


# --------------------------------------------------------------------- feedback
def upsert_feedback(conn: Connection, message_id: str, owner_id: str, rating: str,
                    reason: str | None, suggested_correction: str | None) -> dict:
    return conn.execute(
        """
        INSERT INTO user_feedback (message_id, owner_id, rating, reason, suggested_correction)
        VALUES (%s, %s, %s, %s, %s)
        ON CONFLICT (message_id, owner_id) DO UPDATE
            SET rating = EXCLUDED.rating, reason = EXCLUDED.reason,
                suggested_correction = EXCLUDED.suggested_correction,
                review_status = 'unreviewed', created_at = now()
        RETURNING id, message_id, rating, reason, suggested_correction, review_status, created_at
        """,
        (message_id, owner_id, rating, reason, suggested_correction),
    ).fetchone()


def feedback_summary(conn: Connection) -> dict:
    return conn.execute(
        """
        SELECT count(*) FILTER (WHERE rating = 'positive') AS positive,
               count(*) FILTER (WHERE rating = 'negative') AS negative,
               count(*) FILTER (WHERE suggested_correction IS NOT NULL) AS with_correction
        FROM user_feedback
        """
    ).fetchone()


# ------------------------------------------------------------------- evaluation
def upsert_dataset(conn: Connection, name: str, description: str, items: list) -> str:
    row = conn.execute(
        """
        INSERT INTO evaluation_datasets (name, description, items) VALUES (%s, %s, %s)
        ON CONFLICT (name) DO UPDATE SET description = EXCLUDED.description,
            items = EXCLUDED.items, updated_at = now()
        RETURNING id
        """,
        (name, description, Jsonb(items)),
    ).fetchone()
    return str(row["id"])


def create_run(conn: Connection, dataset_id: str, config: dict) -> str:
    row = conn.execute(
        "INSERT INTO evaluation_results (dataset_id, config) VALUES (%s, %s) RETURNING id",
        (dataset_id, Jsonb(config)),
    ).fetchone()
    return str(row["id"])


def finish_run(conn: Connection, run_id: str, status: str, metrics: dict | None = None,
               per_item: list | None = None, error: str | None = None) -> None:
    conn.execute(
        """
        UPDATE evaluation_results SET status = %s, metrics = %s, per_item = %s, error = %s,
               finished_at = now() WHERE id = %s
        """,
        (status, Jsonb(metrics or {}), Jsonb(per_item or []), error, run_id),
    )


def list_runs(conn: Connection, limit: int = 10, with_items: bool = False) -> list[dict]:
    items = "r.per_item," if with_items else ""
    return conn.execute(
        f"""
        SELECT r.id, d.name AS dataset, r.status, r.metrics, {items} r.config, r.error,
               r.started_at, r.finished_at, jsonb_array_length(d.items) AS item_count
        FROM evaluation_results r JOIN evaluation_datasets d ON d.id = r.dataset_id
        ORDER BY r.started_at DESC LIMIT %s
        """,
        (limit,),
    ).fetchall()


def get_run(conn: Connection, run_id: str) -> dict | None:
    return conn.execute(
        """
        SELECT r.*, d.name AS dataset FROM evaluation_results r
        JOIN evaluation_datasets d ON d.id = r.dataset_id WHERE r.id = %s
        """,
        (run_id,),
    ).fetchone()


def operational_metrics(conn: Connection) -> dict:
    """Live quality numbers from production logs (as opposed to offline evaluation)."""
    answers = conn.execute(
        """
        SELECT count(*) AS total,
               count(*) FILTER (WHERE answer_status = 'verified') AS verified,
               count(*) FILTER (WHERE answer_status = 'corrected') AS corrected,
               count(*) FILTER (WHERE answer_status = 'insufficient_evidence') AS insufficient_evidence,
               round(avg(confidence)::numeric, 3) AS avg_confidence,
               round(avg(correction_attempts)::numeric, 3) AS avg_correction_attempts
        FROM chat_messages WHERE role = 'assistant' AND answer_status IS NOT NULL
        """
    ).fetchone()
    first_pass = conn.execute(
        """
        SELECT count(*) AS validated, count(*) FILTER (WHERE passed) AS passed_first_time,
               round(avg(validation_ms)::numeric) AS avg_validation_ms
        FROM answer_validation_logs WHERE attempt = 0
        """
    ).fetchone()
    retrieval = conn.execute(
        """
        SELECT count(*) AS searches, count(*) FILTER (WHERE NOT sufficient) AS insufficient,
               round(avg(attempts)::numeric, 2) AS avg_attempts,
               round(avg(top_score)::numeric, 3) AS avg_top_score
        FROM retrieval_logs
        """
    ).fetchone()
    return {"answers": answers, "validation": first_pass, "retrieval": retrieval}
