-- Hybrid RAG chatbot schema. Idempotent: safe to run on every startup.
CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------- documents
CREATE TABLE IF NOT EXISTS documents (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id    TEXT NOT NULL DEFAULT 'default',
    filename    TEXT NOT NULL,
    doc_type    TEXT NOT NULL,
    visibility  TEXT NOT NULL DEFAULT 'private' CHECK (visibility IN ('private', 'shared')),
    status      TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'processing', 'ready', 'failed')),
    error       TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (owner_id, filename)
);

-- Registry of embedding models. Every vector row points at one of these, and
-- every vector query filters on the active model, so vectors produced by
-- different models (or dimensions) can never be compared with each other.
CREATE TABLE IF NOT EXISTS embedding_models (
    id          SERIAL PRIMARY KEY,
    name        TEXT NOT NULL,
    version     TEXT NOT NULL DEFAULT '',
    dimension   INTEGER NOT NULL CHECK (dimension > 0),
    normalized  BOOLEAN NOT NULL DEFAULT TRUE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (name, version, dimension, normalized)
);

CREATE TABLE IF NOT EXISTS document_versions (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id         UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    version_number      INTEGER NOT NULL,
    content_hash        TEXT NOT NULL,              -- sha256 of the uploaded file
    file_path           TEXT NOT NULL,
    file_size           BIGINT NOT NULL,
    page_count          INTEGER NOT NULL DEFAULT 0,
    chunk_count         INTEGER NOT NULL DEFAULT 0,
    chunks_embedded     INTEGER NOT NULL DEFAULT 0, -- newly embedded
    chunks_reused       INTEGER NOT NULL DEFAULT 0, -- embeddings copied from unchanged chunks
    chunk_size          INTEGER,
    chunk_overlap       INTEGER,
    embedding_model_id  INTEGER REFERENCES embedding_models(id),
    is_current          BOOLEAN NOT NULL DEFAULT FALSE,
    reason              TEXT NOT NULL DEFAULT 'upload' CHECK (reason IN ('upload', 'reprocess')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (document_id, version_number)
);
CREATE INDEX IF NOT EXISTS idx_versions_hash ON document_versions (content_hash);
CREATE UNIQUE INDEX IF NOT EXISTS idx_versions_one_current
    ON document_versions (document_id) WHERE is_current;

CREATE TABLE IF NOT EXISTS document_chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    version_id      UUID NOT NULL REFERENCES document_versions(id) ON DELETE CASCADE,
    document_id     UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    content         TEXT NOT NULL,
    content_hash    TEXT NOT NULL,                  -- sha256 of the chunk text
    page_number     INTEGER,
    section_heading TEXT,
    token_count     INTEGER NOT NULL DEFAULT 0,
    metadata        JSONB NOT NULL DEFAULT '{}',
    tsv             TSVECTOR GENERATED ALWAYS AS (
                        setweight(to_tsvector('english', coalesce(section_heading, '')), 'A') ||
                        setweight(to_tsvector('english', content), 'B')
                    ) STORED,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (version_id, chunk_index)
);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON document_chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON document_chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON document_chunks (document_id, content_hash);

-- The vector column is intentionally dimensionless so the dimension is a
-- configuration value. The application creates one partial HNSW index per
-- embedding model: ((embedding::vector(N)) vector_cosine_ops) WHERE model_id = M.
CREATE TABLE IF NOT EXISTS document_embeddings (
    id          BIGSERIAL PRIMARY KEY,
    chunk_id    UUID NOT NULL REFERENCES document_chunks(id) ON DELETE CASCADE,
    model_id    INTEGER NOT NULL REFERENCES embedding_models(id),
    embedding   VECTOR NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (chunk_id, model_id)
);
CREATE INDEX IF NOT EXISTS idx_embeddings_model ON document_embeddings (model_id);

-- ------------------------------------------------------------ conversations
CREATE TABLE IF NOT EXISTS conversations (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    owner_id    TEXT NOT NULL DEFAULT 'default',
    title       TEXT NOT NULL DEFAULT 'New conversation',
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_conversations_owner ON conversations (owner_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_messages (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id     UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role                TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content             TEXT NOT NULL,
    rewritten_query     TEXT,
    answer_status       TEXT,     -- verified | corrected | insufficient_evidence | no_retrieval | error
    confidence          REAL,
    correction_attempts INTEGER NOT NULL DEFAULT 0,
    citations           JSONB NOT NULL DEFAULT '[]',
    details             JSONB NOT NULL DEFAULT '{}',   -- structured trace: scores and decisions
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON chat_messages (conversation_id, created_at);

-- --------------------------------------------------------------------- logs
-- Logs hold ids, scores and timings only; no document text.
CREATE TABLE IF NOT EXISTS retrieval_logs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    message_id      UUID REFERENCES chat_messages(id) ON DELETE CASCADE,
    query_chars     INTEGER NOT NULL DEFAULT 0,
    strategy        TEXT NOT NULL DEFAULT 'hybrid',
    attempts        INTEGER NOT NULL DEFAULT 1,
    vector_count    INTEGER NOT NULL DEFAULT 0,
    keyword_count   INTEGER NOT NULL DEFAULT 0,
    fused_count     INTEGER NOT NULL DEFAULT 0,
    reranked_count  INTEGER NOT NULL DEFAULT 0,
    top_score       REAL,
    sufficient      BOOLEAN NOT NULL DEFAULT TRUE,
    timings_ms      JSONB NOT NULL DEFAULT '{}',
    results         JSONB NOT NULL DEFAULT '[]',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_retrieval_logs_message ON retrieval_logs (message_id);
CREATE INDEX IF NOT EXISTS idx_retrieval_logs_created ON retrieval_logs (created_at DESC);

CREATE TABLE IF NOT EXISTS answer_validation_logs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    message_id      UUID REFERENCES chat_messages(id) ON DELETE CASCADE,
    attempt         INTEGER NOT NULL DEFAULT 0,       -- 0 = first answer, 1..n = corrections
    passed          BOOLEAN NOT NULL,
    scores          JSONB NOT NULL DEFAULT '{}',
    errors          JSONB NOT NULL DEFAULT '[]',
    claim_count     INTEGER NOT NULL DEFAULT 0,
    supported_count INTEGER NOT NULL DEFAULT 0,
    validation_ms   INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_validation_logs_message ON answer_validation_logs (message_id);
CREATE INDEX IF NOT EXISTS idx_validation_logs_failed
    ON answer_validation_logs (created_at DESC) WHERE NOT passed;

-- ----------------------------------------------------------------- feedback
-- Feedback is stored for review only. Nothing here feeds the knowledge base.
CREATE TABLE IF NOT EXISTS user_feedback (
    id                   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    message_id           UUID NOT NULL REFERENCES chat_messages(id) ON DELETE CASCADE,
    owner_id             TEXT NOT NULL DEFAULT 'default',
    rating               TEXT NOT NULL CHECK (rating IN ('positive', 'negative')),
    reason               TEXT,
    suggested_correction TEXT,
    review_status        TEXT NOT NULL DEFAULT 'unreviewed'
                         CHECK (review_status IN ('unreviewed', 'accepted', 'rejected')),
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (message_id, owner_id)
);

-- --------------------------------------------------------------- evaluation
CREATE TABLE IF NOT EXISTS evaluation_datasets (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name        TEXT NOT NULL UNIQUE,
    description TEXT,
    items       JSONB NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    dataset_id  UUID NOT NULL REFERENCES evaluation_datasets(id) ON DELETE CASCADE,
    status      TEXT NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'completed', 'failed')),
    config      JSONB NOT NULL DEFAULT '{}',
    metrics     JSONB NOT NULL DEFAULT '{}',
    per_item    JSONB NOT NULL DEFAULT '[]',
    error       TEXT,
    started_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_eval_results_dataset ON evaluation_results (dataset_id, started_at DESC);
