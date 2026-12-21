"""Central configuration. Every tunable lives here and is read from the environment."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    # --- service
    app_name: str = "Hybrid RAG Chatbot"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # --- database
    database_url: str = "postgresql://rag:rag_local_dev@localhost:5433/rag"
    db_pool_min: int = 1
    db_pool_max: int = 10
    schema_path: str = str(REPO_DIR / "database" / "schema.sql")

    # --- storage / uploads
    storage_dir: str = str(BACKEND_DIR / "storage")
    max_upload_mb: int = 25
    allowed_extensions: str = "pdf,docx,txt,csv,xlsx"

    # --- models
    model_cache_dir: str = str(BACKEND_DIR / ".model_cache")
    device: str = "auto"  # auto | cpu | cuda
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_model_version: str = ""  # free-form tag; change it to force a re-embed
    embedding_dimension: int = 768
    embedding_normalize: bool = True
    embedding_batch_size: int = 32
    # bge v1.5 models expect this prefix on queries (not on passages).
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "
    reranker_model: str = "BAAI/bge-reranker-base"
    nli_model: str = "cross-encoder/nli-deberta-v3-base"

    # --- chunking (sizes in whitespace-delimited words)
    chunk_size: int = 220
    chunk_overlap: int = 40

    # --- LLM
    llm_provider: str = "ollama"  # ollama | openai
    llm_model: str = "qwen3.5:4b"
    ollama_base_url: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""  # only ever read from the environment
    llm_temperature: float = 0.1
    llm_context_tokens: int = 8192
    llm_max_output_tokens: int = 700
    llm_timeout_s: float = 180.0
    # Optional separate model for the LLM-judged parts of validation
    # (completeness only). Empty = reuse the generator's provider/model.
    validator_llm_provider: str = ""
    validator_llm_model: str = ""
    validator_llm_enabled: bool = True

    # --- retrieval
    vector_top_k: int = 20
    keyword_top_k: int = 20
    fusion_top_k: int = 15
    final_top_k: int = 5
    overview_batch: int = 8  # chunks summarised per LLM call
    overview_max_chunks: int = 96  # longer documents are sampled evenly down to this
    similarity_threshold: float = 0.30  # cosine similarity floor for vector hits
    rerank_threshold: float = 0.05  # reranker probability floor for final context
    rrf_k: int = 60
    rrf_vector_weight: float = 1.0
    rrf_keyword_weight: float = 1.0
    # Retrieval counts as "sufficient" when the best reranked chunk reaches this.
    retrieval_min_top_score: float = 0.25
    adaptive_max_retries: int = 2
    max_subqueries: int = 3
    history_turns: int = 4

    # --- contextual compression
    compression_enabled: bool = True
    compression_min_words: int = 120  # chunks shorter than this are passed through
    compression_keep_ratio: float = 0.6

    # --- validation / correction
    nli_entail_threshold: float = 0.50
    nli_contradiction_threshold: float = 0.80
    lexical_support_threshold: float = 0.70
    min_supported_ratio: float = 1.0  # share of claims that must be supported to pass
    # question~answer embedding cosine; calibrated on bge-base (see README)
    answer_relevance_threshold: float = 0.45
    max_correction_attempts: int = 2
    # Also rewrite answers that passed validation but drew a warning (e.g. "may be
    # incomplete"). Off by default: it costs an LLM call and tends to pad answers.
    improve_on_warnings: bool = False

    # --- security
    api_key: str = ""  # empty = auth disabled (local development)
    rate_limit_per_minute: int = 120
    max_query_chars: int = 2000

    # --- evaluation
    evaluation_dir: str = str(REPO_DIR / "evaluation")

    @property
    def allowed_extension_set(self) -> set[str]:
        return {e.strip().lower() for e in self.allowed_extensions.split(",") if e.strip()}

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    def public_dict(self) -> dict:
        """Configuration safe to show in the UI / store with evaluation runs."""
        hidden = {"openai_api_key", "api_key", "database_url"}
        return {k: v for k, v in self.model_dump().items() if k not in hidden}


@lru_cache
def get_settings() -> Settings:
    return Settings()
