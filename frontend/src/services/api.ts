// Typed client for the backend REST API.

export const API_URL: string = (import.meta.env.VITE_API_URL as string | undefined) ?? "http://localhost:8010";

export interface DocumentInfo {
  id: string;
  filename: string;
  doc_type: string;
  status: "pending" | "processing" | "ready" | "failed";
  error: string | null;
  version_number: number | null;
  page_count: number | null;
  chunk_count: number | null;
  chunks_embedded: number | null;
  chunks_reused: number | null;
  embedding_model: string | null;
  updated_at: string;
}

export interface Chunk {
  source?: number;
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number | null;
  section_heading: string | null;
  content: string;
  context_text?: string | null;
  vector_score: number | null;
  vector_rank: number | null;
  keyword_score: number | null;
  keyword_rank: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
}

export interface Citation {
  source: number;
  chunk_id: string;
  document_id: string;
  document_name: string;
  page_number: number | null;
  section_heading: string | null;
  version: number;
  excerpt: string;
  url: string;
  rerank_score: number | null;
}

export interface Issue {
  type: string;
  severity: "blocking" | "warning";
  message: string;
  claim_index: number | null;
  claim: string | null;
  source: number | null;
}

export interface ClaimVerdict {
  index: number;
  text: string;
  citations: number[];
  is_factual: boolean;
  verdict: "supported" | "contradicted" | "unsupported" | "not_checked";
  method: string | null;
  entailment: number;
  contradiction: number;
  lexical_overlap: number;
  supporting_sources: number[];
  evidence: string | null;
  citation_status: string;
}

export interface SourceRef {
  source: number;
  document: string;
  page: number | null;
  version: number;
  uploaded: string;
  excerpt: string;
}

export interface Conflict {
  claim: string;
  source_a: SourceRef;
  source_b: SourceRef;
  more_recent_upload: string;
  disclosed_in_answer: boolean;
}

export interface ValidationReport {
  passed: boolean;
  abstained: boolean;
  scores: Record<string, number | null>;
  errors: Issue[];
  claims: ClaimVerdict[];
  conflicts: Conflict[];
}

export interface CorrectionAttempt {
  attempt: number;
  answer: string;
  actions: string[];
  passed: boolean;
  scores: Record<string, number | null>;
  errors: Issue[];
}

export interface RetrievalAttempt {
  strategy: string;
  query: string;
  selected: boolean;
  sufficient: boolean;
  top_score: number | null;
  vector_count: number;
  keyword_count: number;
  fused_count: number;
  final_count: number;
  vector_results: Chunk[];
  keyword_results: Chunk[];
  rrf_results: Chunk[];
  reranked_results: Chunk[];
  final_results: Chunk[];
}

export interface Confidence {
  score: number | null;
  label: "high" | "medium" | "low" | "not_applicable";
  components: Record<string, number>;
  caps: string[];
}

export type AnswerStatus = "verified" | "corrected" | "insufficient_evidence" | "no_retrieval" | "error";

export interface ChatAnswer {
  message_id?: string;
  conversation_id?: string;
  question: string;
  answer: string;
  status: AnswerStatus;
  citations: Citation[];
  confidence: Confidence;
  validation: {
    passed: boolean | null;
    abstained: boolean;
    scores: Record<string, number | null>;
    errors: Issue[];
    warnings: Issue[];
    claims: ClaimVerdict[];
    conflicts: Conflict[];
    first_pass?: boolean;
  };
  correction: { attempts: number; corrected: boolean; history: CorrectionAttempt[] };
  retrieval: { sufficient: boolean; attempts: RetrievalAttempt[]; context: Chunk[] };
  debug: {
    original_query: string;
    rewritten_query: string;
    query_understanding?: {
      intent: string;
      keywords: string[];
      entities: string[];
      sub_queries: string[];
      expanded_abbreviations: Record<string, string>;
      method: string;
    };
    compression?: { words_before: number; words_after: number };
    generated_answer?: string;
    validation_report?: ValidationReport;
    detected_errors?: Issue[];
    corrected_answer?: string | null;
    final_validation_report?: ValidationReport;
    models?: Record<string, string | null>;
  };
  timings_ms: Record<string, number>;
  feedback?: "positive" | "negative" | null;
}

export interface Conversation {
  id: string;
  title: string;
  updated_at: string;
  message_count: number;
}

export interface Health {
  status: string;
  database: string;
  models: { status: string; error: string | null };
  llm: { provider: string; model: string; available: boolean };
  embeddings?: { documents_needing_reprocess: { id: string; filename: string }[] };
}

export interface EvaluationRun {
  id: string;
  dataset: string;
  status: "running" | "completed" | "failed";
  metrics: Record<string, Record<string, number | null> | number>;
  error: string | null;
  started_at: string;
  finished_at: string | null;
  item_count: number;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch {
    throw new ApiError(0, `Cannot reach the API at ${API_URL}. Is the backend running?`);
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.errors?.map((e: { field: string; message: string }) => `${e.field}: ${e.message}`).join("; ")
        || body.detail || detail;
    } catch { /* non-JSON error body */ }
    throw new ApiError(response.status, detail);
  }
  return response.json() as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

interface StoredMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  answer_status: AnswerStatus | null;
  citations: Citation[];
  details: Partial<ChatAnswer>;
  feedback: "positive" | "negative" | null;
}

export const api = {
  health: () => request<Health>("/api/health"),

  listDocuments: () => request<{ documents: DocumentInfo[] }>("/api/documents").then((r) => r.documents),
  uploadDocument: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<{ outcome: string; document: DocumentInfo }>("/api/documents/upload", { method: "POST", body: form });
  },
  deleteDocument: (id: string) => request(`/api/documents/${id}`, { method: "DELETE" }),
  reprocessDocument: (id: string) => request(`/api/documents/${id}/reprocess`, { method: "POST" }),

  chat: (question: string, conversationId?: string) =>
    request<ChatAnswer>("/api/chat", json({ question, conversation_id: conversationId ?? null })),
  listConversations: () =>
    request<{ conversations: Conversation[] }>("/api/chat/history").then((r) => r.conversations),
  deleteConversation: (id: string) => request(`/api/chat/${id}`, { method: "DELETE" }),

  /** Loads a stored conversation and rebuilds the same shape /api/chat returns. */
  getConversation: async (id: string): Promise<ChatAnswer[]> => {
    const { messages } = await request<{ messages: StoredMessage[] }>(`/api/chat/${id}`);
    const turns: ChatAnswer[] = [];
    let question = "";
    for (const message of messages) {
      if (message.role === "user") {
        question = message.content;
        continue;
      }
      const d = message.details;
      turns.push({
        message_id: message.id,
        conversation_id: id,
        question,
        answer: message.content,
        status: message.answer_status ?? "verified",
        citations: message.citations ?? [],
        confidence: d.confidence ?? { score: null, label: "not_applicable", components: {}, caps: [] },
        validation: d.validation ?? { passed: null, abstained: false, scores: {}, errors: [], warnings: [], claims: [], conflicts: [] },
        correction: d.correction ?? { attempts: 0, corrected: false, history: [] },
        retrieval: d.retrieval ?? { sufficient: false, attempts: [], context: [] },
        debug: d.debug ?? { original_query: question, rewritten_query: question },
        timings_ms: d.timings_ms ?? {},
        feedback: message.feedback,
      });
    }
    return turns;
  },

  feedback: (messageId: string, rating: "positive" | "negative", reason?: string, suggestedCorrection?: string) =>
    request("/api/feedback", json({
      message_id: messageId, rating, reason: reason || null, suggested_correction: suggestedCorrection || null,
    })),

  evaluationMetrics: () =>
    request<{ latest: EvaluationRun | null; runs: EvaluationRun[] }>("/api/evaluation/metrics"),
  runEvaluation: () => request<{ run_id: string }>("/api/evaluation/run", json({ inject_faults: true })),
};
