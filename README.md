# Hybrid RAG Chatbot with Self-Validation and Auto-Correction

A chatbot that answers questions from **your own documents**. Before showing an answer, it
**checks every sentence against your documents** and removes or corrects what it cannot prove.
Everything runs on your computer. No paid API is needed.

**Contents:** [What it does](#1-what-it-does) · [Topics used](#2-topics-and-technologies-used) ·
[How it works](#3-how-the-project-works-in-detail) · [Folder structure](#4-folder-structure) ·
[Every file explained](#5-every-file-explained) · [How to run](#6-how-to-run-it) ·
[Settings](#7-important-settings) · [API](#8-api) · [Database](#9-database-tables) ·
[Testing and results](#10-testing-and-results) · [Problems and fixes](#11-common-problems) ·
[Limitations](#12-limitations-and-future-work) · [Word list](#13-word-list)

---

## 1. What it does

- You upload PDF, Word, text, CSV or Excel files.
- You ask a question in normal language. Spelling mistakes are fine.
- It finds the right parts of your files and writes an answer with source numbers like `[1]`.
- A second model checks the answer. Wrong or unproven sentences are fixed or removed.
- If it cannot prove an answer, it says so. It does not guess.
- It can summarize a whole document and list its important terms.
- It tells you when two documents disagree.

**A normal chatbot can make things up** (this is called *hallucination*). This project is built
to catch that.

---

## 2. Topics and technologies used

### AI topics

| Topic | Simple meaning | Where it is used |
|---|---|---|
| RAG (Retrieval-Augmented Generation) | First find text, then let the AI answer from that text | Whole project |
| Chunking | Cut a long document into small parts | `ingestion/chunking.py` |
| Embeddings | Turn text into a list of numbers that shows its meaning | `embeddings/service.py` |
| Vector search | Find text with a similar *meaning* | `retrieval/vector.py` |
| Keyword search (BM25-style) | Find text with the same *words* | `retrieval/keyword.py` |
| Hybrid search | Use both searches together | `retrieval/hybrid.py` |
| RRF (Reciprocal Rank Fusion) | Join two result lists into one, using positions | `retrieval/fusion.py` |
| Reranking (cross-encoder) | A careful second scoring of the best results | `reranking/reranker.py` |
| Contextual compression | Remove sentences that do not help | `retrieval/compression.py` |
| Query rewriting | Turn your question into a better search sentence | `query_processing/processor.py` |
| Prompt engineering | Writing clear rules for the AI | `generation/generator.py` |
| NLI (Natural Language Inference) | Does text A support or oppose sentence B? | `validation/nli.py` |
| Hallucination detection | Finding made-up statements | `validation/validator.py` |
| Self-correction | Fix the answer and check it again | `correction/corrector.py` |
| Evaluation metrics | Numbers that measure quality (Recall, MRR, nDCG and more) | `evaluation/` |

### Software used

| Part | Tools |
|---|---|
| Backend | Python, FastAPI, Pydantic, Uvicorn |
| Frontend | React, TypeScript, Vite, plain CSS |
| Database | PostgreSQL, pgvector, full-text search |
| AI libraries | sentence-transformers, PyTorch, Ollama |
| File reading | PyMuPDF (PDF), python-docx (Word), pandas and openpyxl (CSV, Excel) |
| Other | Docker, pytest, REST API |

### AI models

| Job | Model |
|---|---|
| Write answers and rewrite questions | `qwen3.5:4b` (through Ollama) |
| Make embeddings (768 numbers) | `BAAI/bge-base-en-v1.5` |
| Rerank results | `BAAI/bge-reranker-base` |
| Check the answer | `cross-encoder/nli-deberta-v3-base` |

---

## 3. How the project works, in detail

### Part A: When you upload a file

```
File -> safety checks -> read text -> clean -> cut into chunks -> make vectors -> save
```

1. **Safety checks.** File type, size and real content are checked.
2. **Duplicate check.** A fingerprint (SHA-256 hash) of the file is made. Same file again: skipped.
   Same name with new content: saved as a new **version**.
3. **Read text.** Headings, tables and page numbers are kept.
4. **Clean.** Extra spaces, page numbers and repeated headers are removed.
5. **Chunk.** About 220 words per chunk, with 40 words repeated between neighbours so ideas are
   not cut in half. Sentences and table rows are never broken.
6. **Embed.** Each chunk becomes a vector. Chunks that did not change are not embedded again.
7. **Save.** Text, vectors and details go into PostgreSQL.

### Part B: When you ask a question

```
Question -> understand it -> vector search + keyword search -> RRF -> rerank
         -> write answer -> check answer -> fix if needed -> show answer
```

1. **Understand.** Fix spelling, expand short forms (MFA), and use chat history to understand
   words like "it". A two-part question is split into two searches.
2. **Search.** Vector search and keyword search run at the same time.
3. **Join (RRF).** Each chunk gets points from its position in both lists. High in both = best.
4. **Rerank.** A stronger model reads the question and each chunk together and picks the best 5.
5. **Weak results?** It rephrases the question or searches wider. If still nothing useful, it says
   the information was not found.
6. **Write.** The language model may use only these chunks and must cite them.
7. **Check and fix** (Part C).
8. **Save** the chat, scores and logs.

### Part C: How answers are checked (the main feature)

The writing model is **never asked "are you correct?"**. A different model checks it.

1. The answer is split into single sentences (**claims**).
2. For each claim, the checker model looks for a sentence or table row that supports it.
3. Extra rules: every **number** must appear in the evidence, and evidence about a different
   product or table row is ignored.
4. **Citations** are checked: does source `[2]` really say this?
5. **Conflicts** are checked: does another document say something different?
6. Is the answer really about your question?

Errors found are named: hallucination, incorrect statement, missing information, contradiction,
irrelevant response, incorrect number, unsupported assumption, incorrect citation.

**Fixing:** a wrong citation is repaired directly. Otherwise it searches for more evidence and
asks the model to rewrite, then checks again (maximum 2 times). If it still fails, you see only
the proven statements.

**Status you see:**

| Status | Meaning |
|---|---|
| Verified | The first answer passed the check |
| Auto-corrected | Something was wrong and was fixed or removed |
| Insufficient evidence | The documents do not prove an answer |
| No lookup needed | A greeting, or a question about the chatbot itself |

**Confidence score** = 25% search quality + 35% claims with evidence + 20% strength of support +
20% correct citations. It is a helpful guide, not a true probability.

### Part D: Summarizing a whole document

Search cannot answer "summarize this PDF", because no single part matches it. So the whole
document is read in groups of 8 chunks. Each group is summarized and checked, and unproven
sentences are removed. Ask: *"Summarize the entire PDF"* or *"Find the important terms in this
entire document"*. A 12-page PDF takes about one minute.

---

## 4. Folder structure

```
hybrid-rag-chatbot/
├── README.md              This guide
├── docker-compose.yml     Starts the database (and optionally the whole app)
├── .gitignore             Files that must not go to GitHub
├── database/
│   └── schema.sql         All database tables
├── backend/               Python server
│   ├── app/
│   │   ├── api/           Web addresses (endpoints)
│   │   ├── core/          Settings, logs, security, text tools
│   │   ├── database/      Database queries
│   │   ├── ingestion/     Read, clean and cut files
│   │   ├── embeddings/    Text to vectors
│   │   ├── retrieval/     Search
│   │   ├── reranking/     Second scoring
│   │   ├── query_processing/  Understand the question
│   │   ├── generation/    Write the answer
│   │   ├── validation/    Check the answer
│   │   ├── correction/    Fix the answer
│   │   ├── services/      Connects all steps
│   │   ├── evaluation/    Measure quality
│   │   └── main.py        Server start
│   └── tests/             Automatic tests
├── frontend/              Website (React)
│   └── src/               components, pages, services
└── evaluation/            Test questions and sample documents
```

---

## 5. Every file explained

### Main folder

| File | What it does |
|---|---|
| `README.md` | This guide |
| `docker-compose.yml` | Runs PostgreSQL with pgvector; the `app` profile also describes backend and frontend containers |
| `.gitignore` | Keeps secrets, downloads and uploads out of Git |
| `database/schema.sql` | Creates the 12 tables and search indexes. Safe to run many times |

### Backend setup

| File | What it does |
|---|---|
| `backend/requirements.txt` | List of Python packages |
| `backend/.env.example` | Example settings file. Copy it to `.env` |
| `backend/Dockerfile` | Recipe for the backend container |
| `backend/.dockerignore` | Files left out of that container |
| `backend/pytest.ini` | Test settings |

Every folder inside `backend/app` and `backend/tests` has an empty `__init__.py`. It tells Python
that the folder is a package.

### `backend/app`

| File | What it does |
|---|---|
| `main.py` | Starts the server, loads models, sets CORS and rate limit, health check |
| **api/** | |
| `api/documents.py` | Upload, list, open, delete and reprocess documents |
| `api/chat.py` | Ask questions, chat history, feedback |
| `api/tools.py` | Search only, check an answer, run and read evaluation |
| `api/schemas.py` | Rules for what each request may contain |
| **core/** | |
| `core/config.py` | Every setting in one place |
| `core/logging.py` | Logs in JSON form with timings. No document text is logged |
| `core/security.py` | API key, user id, rate limit, upload checks |
| `core/text.py` | Split sentences, find numbers and keywords |
| **database/** | |
| `database/connection.py` | Connects to PostgreSQL and applies the schema |
| `database/documents_repo.py` | Queries for documents, versions, chunks, vectors |
| `database/chat_repo.py` | Queries for chats, logs, feedback, evaluation |
| **ingestion/** | |
| `ingestion/parsers.py` | Reads PDF, Word, text, CSV and Excel |
| `ingestion/cleaning.py` | Removes noise from the text |
| `ingestion/chunking.py` | Cuts text into chunks with heading and page number |
| `ingestion/pipeline.py` | Runs the upload steps, handles versions and errors |
| **embeddings/** | |
| `embeddings/service.py` | Loads the embedding model and makes vectors |
| **retrieval/** | |
| `retrieval/types.py` | The shape of a search result and its scores |
| `retrieval/vector.py` | Search by meaning |
| `retrieval/keyword.py` | Search by words |
| `retrieval/fusion.py` | RRF: joins the two lists |
| `retrieval/hybrid.py` | Runs the full search and retries when results are weak |
| `retrieval/compression.py` | Trims chunks to useful sentences |
| **other steps** | |
| `reranking/reranker.py` | Scores and orders the best chunks |
| `query_processing/processor.py` | Fixes and rewrites the question |
| `generation/llm.py` | Talks to Ollama or an OpenAI-style API |
| `generation/generator.py` | Prompt rules; writes and rewrites answers |
| `validation/claims.py` | Splits an answer into claims |
| `validation/nli.py` | The checker model |
| `validation/validator.py` | Checks claims, citations, conflicts and relevance |
| `validation/confidence.py` | Calculates the confidence score |
| `correction/corrector.py` | Fixes answers and checks them again |
| `services/chat_service.py` | The manager: calls every step in order |
| `services/overview.py` | Detects and handles whole-document summaries |
| **evaluation/** | |
| `evaluation/metrics.py` | Formulas for Recall, Precision, MRR, nDCG and others |
| `evaluation/runner.py` | Runs all test questions and saves results |
| `evaluation/__main__.py` | Lets you run evaluation from the terminal |

### `backend/tests`

| File | What it tests |
|---|---|
| `conftest.py` | Shared setup: a separate test database and sample files |
| `test_ingestion_unit.py` | Reading, cleaning, chunking |
| `test_ingestion_integration.py` | Saving, versions, duplicates, parallel uploads |
| `test_retrieval.py` | Search, RRF, reranking, access control |
| `test_query_and_generation.py` | Question understanding and answer writing |
| `test_validation.py` | Catching wrong answers and fixing them |
| `test_overview.py` | Detecting summary requests |
| `test_api.py` | The web endpoints, from start to end |
| `test_evaluation.py` | Metrics, rate limit, a short evaluation run |

### `frontend`

| File | What it does |
|---|---|
| `index.html` | The single web page |
| `package.json` | Packages and commands |
| `package-lock.json` | Exact package versions (made automatically) |
| `tsconfig.json` | TypeScript settings |
| `vite.config.ts` | Build tool settings |
| `.env.example` | Backend address |
| `Dockerfile`, `.dockerignore` | Container recipe and excluded files |
| `src/main.tsx` | Starts React |
| `src/App.tsx` | Root component |
| `src/pages/ChatPage.tsx` | The main screen and its data |
| `src/components/Sidebar.tsx` | Chat history and document upload |
| `src/components/Message.tsx` | A question, its answer, sources, checks and feedback |
| `src/components/Scores.tsx` | Score bars, status label, confidence meter |
| `src/components/DebugPanel.tsx` | Developer panel: search results, scores, evaluation |
| `src/services/api.ts` | All calls to the backend |
| `src/styles.css` | Colours and layout, light and dark |

### `evaluation`

| File | What it does |
|---|---|
| `dataset.json` | 25 test questions with expected answers and sources |
| `make_sample_docs.py` | Creates the sample documents |
| `sample_docs/employee_handbook.pdf` | Leave, expenses, probation, bonus table |
| `sample_docs/it_security_policy.docx` | Passwords, MFA, devices, data keeping |
| `sample_docs/remote_work_policy_2023.txt` | Old remote work rules |
| `sample_docs/remote_work_policy_2025.docx` | New rules (differs from 2023 on purpose) |
| `sample_docs/product_catalog.csv` | Products and prices |
| `sample_docs/support_plans.xlsx` | Support plans and offices |

The company "Helios Dynamics" in these files is made up.

---

## 6. How to run it

**You need:** Python 3.12, Node.js 20 or newer, Docker Desktop (open it first), and
[Ollama](https://ollama.com).

```powershell
ollama pull qwen3.5:4b          # the answer model (once)
git clone https://github.com/Prajwal25xD/ChatBot.git
cd ChatBot
```

**Terminal 1: database and backend**

```powershell
docker compose up -d db
cd backend
python -m venv .venv
.\.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip install -r requirements.txt
copy .env.example .env          # optional
.\.venv\Scripts\python -m uvicorn app.main:app --port 8010
```

**Terminal 2: website**

```powershell
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173**. Upload a file, wait for `ready`, and ask a question.

The first start downloads about 2.3 GB of models, so it is slow once. Next time you only need
`docker compose up -d db`, the `uvicorn` command and `npm run dev`. With an NVIDIA GPU, install
the CUDA build of torch and set `DEVICE=cuda`.

**All in Docker (not yet tested):** `docker compose --profile app up -d --build`

**Questions to try with the sample files:**

- How many days of annual leave do employees get?
- How many days per week can I work remotely? *(shows a conflict between documents)*
- What is the price of the Courier Bot XL?
- Summarize the entire document.
- Who is the CEO? *(should say it was not found)*

---

## 7. Important settings

Put these in `backend/.env`. The full list is in `backend/.env.example`.

| Setting | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER`, `LLM_MODEL` | `ollama`, `qwen3.5:4b` | Which model writes answers |
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | empty key | For OpenAI-style services |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | 220, 40 | Chunk size in words |
| `VECTOR_TOP_K`, `KEYWORD_TOP_K` | 20, 20 | Results from each search |
| `FUSION_TOP_K`, `FINAL_TOP_K` | 15, 5 | Results after RRF and after reranking |
| `SIMILARITY_THRESHOLD`, `RERANK_THRESHOLD` | 0.30, 0.05 | Minimum scores |
| `MAX_CORRECTION_ATTEMPTS` | 2 | Times to try fixing an answer |
| `API_KEY` | empty | Set it to require a key |
| `MAX_UPLOAD_MB` | 25 | Largest file |

Never put real keys in GitHub. `.env` is already ignored.

---

## 8. API

See and try all endpoints at http://localhost:8010/docs.

| Method | Path | Use |
|---|---|---|
| POST | `/api/documents/upload` | Upload a file |
| GET | `/api/documents`, `/api/documents/{id}` | List, details |
| GET | `/api/documents/{id}/file` | Open the original file |
| DELETE | `/api/documents/{id}` | Delete |
| POST | `/api/documents/{id}/reprocess` | Process again |
| POST | `/api/chat` | Ask a question |
| GET | `/api/chat/history`, `/api/chat/{id}` | Old chats |
| DELETE | `/api/chat/{id}` | Delete a chat |
| POST | `/api/retrieval/search` | Search only, with scores |
| POST | `/api/validation/validate` | Check any answer |
| POST | `/api/feedback` | Like, dislike, suggest a fix (saved for a person to review) |
| GET, POST | `/api/evaluation/metrics`, `/api/evaluation/run` | Quality results |
| GET | `/api/health`, `/api/config` | Status and settings |

---

## 9. Database tables

| Table | Stores |
|---|---|
| `documents` | One row per file |
| `document_versions` | Each version of a file |
| `document_chunks` | Chunk text, page, heading, keyword index |
| `document_embeddings` | Vectors |
| `embedding_models` | Which model made the vectors, so different models are never mixed |
| `conversations`, `chat_messages` | Chats |
| `retrieval_logs`, `answer_validation_logs` | Search and checking records |
| `user_feedback` | Your ratings |
| `evaluation_datasets`, `evaluation_results` | Tests and scores |

---

## 10. Testing and results

```powershell
cd backend
.\.venv\Scripts\python -m pytest tests -q      # 81 tests
.\.venv\Scripts\python -m app.evaluation       # 25 test questions
```

The database and Ollama must be running, or those tests are skipped.

| Measure | Result | Meaning |
|---|---|---|
| Recall@5 / MRR | 1.00 / 1.00 | The right chunk was found, and ranked first |
| Faithfulness | 1.00 | Answers matched the documents |
| Answer correctness | 1.00 | Expected facts were present |
| Citation accuracy | 1.00 | Sources were right |
| Unanswerable questions refused | 3 of 3 | No guessing |
| Conflicts found | 2 of 2 | |
| Wrong numbers added on purpose | 19 of 19 caught and fixed | |

**Be careful with these numbers.** The test documents are small, clean and made up, and the
settings were tuned on them. They were measured before the latest summary and conflict changes.
Real documents will score lower.

---

## 11. Common problems

| Problem | Fix |
|---|---|
| "API unreachable" | Start the backend (Terminal 1) |
| Database connection error | Open Docker Desktop, run `docker compose up -d db` |
| "Language model is unavailable" | Start Ollama and check `ollama list` shows your model |
| "Insufficient evidence" | Ask a clearer question, or ask for "the entire document" for summaries |
| Document shows `failed` | Scanned PDFs have no text. Run OCR first |
| Port already in use | Change the port; if the backend port changes, set `VITE_API_URL` in `frontend/.env` |
| Code change has no effect | Restart the backend |

---

## 12. Limitations and future work

**Today**

- Login is very basic (a user name header and an optional key). Do not put this on the public
  internet as it is.
- Keyword search is *like* BM25 but not exactly BM25.
- The checker works sentence by sentence. Answers that calculate totals or join many sentences
  may be rejected, and some true sentences may be removed.
- English works best.
- Only PDF and Excel sources have page or sheet numbers. Scanned PDFs are not read.
- Answers appear all at once and take a few seconds.
- The completeness check uses the writing model unless `VALIDATOR_LLM_MODEL` is set.
- Old file versions are never deleted automatically.

**Ideas to add next:** real login, OCR for scanned files, streaming answers, images and charts,
more languages, true BM25, a cloud deployment guide.

---

## 13. Word list

| Word | Meaning |
|---|---|
| LLM | Large Language Model, the AI that writes text |
| Chunk | A small piece of a document |
| Vector / embedding | Numbers that describe meaning |
| Top-K | The best K results |
| Citation | Which source a sentence came from |
| Claim | One statement that can be checked |
| Hallucination | A made-up statement |
| Endpoint | A web address the program listens on |
