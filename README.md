# Hybrid RAG Chatbot with Self-Validation and Auto-Correction

Answers questions from your documents, then **checks its own answer claim by claim against the
sources with a separate model** and corrects it before you see it. If an answer cannot be
verified, it says so instead of guessing.

## Quick start (Windows, local)

Prerequisites: Python 3.12, Node 20+, Docker, and [Ollama](https://ollama.com) with a chat model
(`ollama pull qwen3.5:4b`, or set `LLM_MODEL` to one you have).

```powershell
# 1. Database (PostgreSQL 16 + pgvector on port 5433)
docker compose up -d db

# 2. Backend (port 8010)
cd backend
python -m venv .venv
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env          # optional; defaults work
.\.venv\Scripts\python -m uvicorn app.main:app --port 8010

# 3. Frontend (port 5173)
cd ..\frontend
npm install
npm run dev
```

Open http://localhost:5173, upload files from `evaluation/sample_docs`, and ask a question.
The first backend start downloads three models (about 2.3 GB) into `backend/.model_cache`.
For GPU inference install a CUDA build of torch instead and set `DEVICE=cuda`.

Everything in containers: `docker compose --profile app up -d --build` (UI on 5173, API on 8010).

## Pipeline

```
Upload -> parse (PyMuPDF / python-docx / pandas) -> clean -> structure-aware chunking
       -> chunk hash -> embed only new chunks -> PostgreSQL (pgvector + tsvector)

Question -> query understanding (intent, spelling, abbreviations, references, sub-queries)
         -> vector search  ┐ in parallel
         -> keyword search ┘ -> RRF fusion -> cross-encoder rerank -> quality check
         -> (weak? adaptive retry: rephrase, widen) -> contextual compression
         -> grounded generation with [n] citations
         -> VALIDATION -> (failed? CORRECTION -> revalidate, up to N times)
         -> answer + citations + confidence + validation status
```

| Component | Choice | Swap via |
|---|---|---|
| Embeddings | `BAAI/bge-base-en-v1.5`, 768-d, normalised, cosine | `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION` |
| Keyword search | PostgreSQL full-text search, `ts_rank_cd` | `retrieval/keyword.py` |
| Fusion | weighted Reciprocal Rank Fusion | `RRF_*` |
| Reranker | `BAAI/bge-reranker-base` | `RERANKER_MODEL` |
| Generator | Ollama or any OpenAI-compatible API | `LLM_PROVIDER`, `LLM_MODEL` |
| Claim checker | `cross-encoder/nli-deberta-v3-base` (NLI) | `NLI_MODEL` |

All settings are environment variables; see `backend/.env.example`.

## How validation works

The generator is never asked whether it was right.

1. **Claim extraction.** The answer is split into sentences deterministically (no LLM).
2. **Evidence check.** Each claim is compared with evidence windows (sentences, table rows) from
   every retrieved chunk by an NLI model: entailment supports it, contradiction refutes it.
   Two deterministic guards apply: every number in the claim must appear in the supporting
   window, and evidence about a different entity (another table row or product code) is ignored.
3. **Citation check.** The cited source must be one that actually supports the claim.
4. **Conflict check.** A claim supported by one document and contradicted by another is a source
   conflict. The answer must report both versions; the UI shows which was uploaded more recently.
5. **Relevance check.** Embedding similarity of question and answer, or reranker relevance of the
   evidence the answer rests on.
6. **Completeness (optional, warning only).** An LLM judge lists facts the answer omitted; a
   finding only counts if the quote it gives is found verbatim in the source it names.

Errors are classified as: hallucination, incorrect factual statement, missing information,
contradictory information, irrelevant response, incorrect numerical values, unsupported
assumption, incorrect citation.

**Correction**, cheapest first: deterministic citation repair (no LLM call); additional retrieval
for unsupported claims; LLM revision given the exact failed claims and reasons. Each result is
revalidated. After `MAX_CORRECTION_ATTEMPTS` failures the user gets a transparent
insufficient-evidence response listing only verified statements, and the failure is logged.

**Confidence** = 0.25 retrieval relevance + 0.35 evidence coverage + 0.20 claim verification +
0.20 citation accuracy, capped when validation fails, sources conflict, or the answer may be
incomplete. It never uses the model's self-reported certainty.

## Ingestion guarantees

- Same file uploaded twice: recognised by SHA-256, nothing reprocessed.
- Same filename, new content: new version; older versions are kept but not searched.
- Unchanged chunks keep their vectors; only new or changed chunks are embedded.
- Every vector row records its embedding model. Queries only touch vectors from the active
  model, and `/api/health` lists documents that need reprocessing after a model change.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/documents/upload` | Upload (multipart `file`); processed in the background |
| GET | `/api/documents`, `/api/documents/{id}` | List; details with versions and chunks |
| GET | `/api/documents/{id}/file` | Original file (citation links) |
| DELETE | `/api/documents/{id}` | Delete document, chunks, vectors |
| POST | `/api/documents/{id}/reprocess` | Re-chunk with current settings |
| POST | `/api/chat` | Ask a question (`question`, optional `conversation_id`) |
| GET | `/api/chat/history`, `/api/chat/{conversation_id}` | Conversations; messages |
| POST | `/api/retrieval/search` | Retrieval only, every stage with scores |
| POST | `/api/validation/validate` | Validate any answer against evidence |
| POST | `/api/feedback` | Rate an answer, suggest a correction (stored for review only) |
| GET / POST | `/api/evaluation/metrics`, `/api/evaluation/run` | Evaluation results; start a run |
| GET | `/api/health`, `/api/config` | Dependency status; non-secret settings |

Interactive docs: http://localhost:8010/docs. Optional headers: `X-User-Id` (documents and chats
are scoped to it) and `X-API-Key` (required when `API_KEY` is set).

## Tests and evaluation

```powershell
cd backend
.\.venv\Scripts\python -m pytest tests -q      # 70 tests
.\.venv\Scripts\python -m app.evaluation       # 25-question evaluation
```

Tests run against real PostgreSQL (a separate `rag_test` database), the real embedding, reranker
and NLI models, and the real LLM. Tests whose service is unreachable are skipped. A scripted LLM
is used only to inject specific faulty answers into the validator and corrector.

Results on the bundled dataset (`evaluation/dataset.json`: 22 answerable questions, 2 of them
with conflicting sources, plus 3 unanswerable), `qwen3.5:4b` on CPU-run local models:

| Metric | Value |
|---|---|
| Recall@5 / MRR / nDCG@5 | 1.00 / 1.00 / 1.00 |
| Precision@5 | 0.23 (one gold chunk per question, five returned) |
| Context precision / recall | 1.00 / 1.00 |
| Faithfulness | 1.00 |
| Answer correctness | 1.00 |
| Citation accuracy | 1.00 |
| Answer relevancy (embedding similarity) | 0.82 |
| Correct refusals on unanswerable questions | 3 / 3 |
| Source conflicts detected | 2 / 2 |
| Injected wrong numbers detected / repaired | 19 / 19 |
| Average latency | 3.0 s |

Read these with care: the corpus is small, synthetic and clean, and the thresholds were tuned
while developing against it. Expect lower numbers on real documents; build a dataset from your
own documents (same JSON format) before trusting the system.

## Known limitations

- Keyword search is BM25-style (`ts_rank_cd`), not true BM25: it has no corpus-wide IDF.
- The completeness judge uses the generator model unless `VALIDATOR_LLM_MODEL` is set. The claim
  checker is always a separate model.
- Claim checking is sentence-level. Answers that combine facts across sentences, or compute
  values (sums, differences), are rejected as unsupported.
- The NLI model is English-only and limited to 384 tokens per pair.
- DOCX, TXT and CSV have no page numbers; scanned PDFs need OCR first (not included).
- Authentication is a stub (`X-User-Id` plus optional shared API key). Replace
  `get_current_user` in `app/core/security.py` with real token validation before exposing it.
- The rate limiter and the embedding-model registry cache are in-memory, single-process.
- Old document versions are kept indefinitely; there is no pruning.
- Answers are not streamed; a request typically takes 3 to 10 seconds.
- Confidence is a heuristic, not a calibrated probability.

## Layout

```
backend/app/   api, core, ingestion, embeddings, retrieval, reranking, query_processing,
               generation, validation, correction, evaluation, database, services
backend/tests/ unit, integration and end-to-end tests
frontend/src/  components, pages, services
database/      schema.sql (12 tables, applied automatically on startup)
evaluation/    dataset.json, sample_docs/, make_sample_docs.py
```
