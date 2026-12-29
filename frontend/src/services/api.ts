import axios from 'axios';

const API_URL = 'http://localhost:8000/api';

export const api = axios.create({
  baseURL: API_URL,
});

export interface DatasetSummary {
  id: number;
  name: string;
  created_at: string;
  document_count?: number;
  chunk_count?: number;
}

export interface ChunkData {
  id: number;
  file_name: string;
  page_number?: number | null;
  section_title?: string | null;
  content: string;
  confidence_score?: number | null;
}

export interface ReflectionData {
  iteration: number;
  retrieved_chunks: ChunkData[];
  draft_answer?: string | null;
  is_supported: boolean;
  confidence: number;
  retrieve_again: boolean;
  new_query?: string | null;
  reason: string;
}

export interface SessionSummary {
  id: string;
  dataset_id: number;
  title: string;
  turn_count: number;
  created_at?: string;
  updated_at: string;
}

export interface SessionMessage {
  role: 'user' | 'assistant';
  content: string;
  id: string;
  reflections?: ReflectionData[] | null;
}

export interface ObservabilityKpis {
  totalDatasets: number;
  totalDocuments: number;
  totalChunks: number;
  totalQueries: number;
  meanConfidence: number;
  firstPassRate: number;
  groundedRate: number;
  reflectionLoopRate: number;
}

export interface DatasetStat {
  dataset_id: number;
  dataset_name: string;
  document_count: number;
  total_queries: number;
  supported_queries: number;
  meanConfidence: number;
  firstPassRate: number;
}

export interface QueryRewrite {
  original_query: string;
  rewritten_query: string;
  reason: string;
  iteration: number;
  created_at: string | null;
}

export interface QueryTrace {
  id: number;
  session_id: string | null;
  session_title: string;
  dataset_name: string;
  user_query: string;
  final_answer: string;
  is_supported: boolean;
  confidence: number;
  iterations: number;
  reflections: ReflectionData[];
  created_at: string | null;
}

export interface MemorySession {
  id: string;
  dataset_name: string;
  title: string;
  turn_count: number;
  rolling_summary: string;
  entity_register: Record<string, unknown>;
  updated_at: string | null;
}

export interface ObservabilityData {
  kpis: ObservabilityKpis;
  datasetStats: DatasetStat[];
  queryRewrites: QueryRewrite[];
  traces: QueryTrace[];
  memorySessions: MemorySession[];
}

export const getDatasets = async (): Promise<DatasetSummary[]> => {
  const res = await api.get('/datasets');
  return res.data;
};

export const createDataset = async (name: string) => {
  const res = await api.post('/datasets', { name });
  return res.data;
};

export const deleteDataset = async (datasetId: number) => {
  const res = await api.delete(`/datasets/${datasetId}`);
  return res.data;
};

export const uploadDocument = async (
  datasetId: number,
  file: File,
  options?: { chunk_size?: number; chunk_overlap?: number; chunk_method?: string; embedding_model?: string }
) => {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('dataset_id', datasetId.toString());

  if (options?.chunk_size) formData.append('chunk_size', options.chunk_size.toString());
  if (options?.chunk_overlap) formData.append('chunk_overlap', options.chunk_overlap.toString());
  if (options?.chunk_method) formData.append('chunk_method', options.chunk_method);
  if (options?.embedding_model) formData.append('embedding_model', options.embedding_model);

  const res = await api.post('/documents/upload', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });
  return res.data;
};

export const chat = async (query: string, datasetId?: number, sessionId?: string) => {
  const res = await api.post('/chat', {
    query,
    dataset_id: datasetId,
    session_id: sessionId
  });
  return res.data;
};

export type ChatStreamEvent =
  | { type: 'meta'; session_id: string }
  | { type: 'status'; stage: string; iteration: number; message: string }
  | { type: 'rewrite'; iteration: number; new_query: string; top_score: number; reason: string }
  | { type: 'thinking'; delta: string }
  | { type: 'token_reset' }
  | { type: 'token'; delta: string }
  | {
      type: 'done';
      session_id: string;
      answer: string;
      sources: ChunkData[];
      reflections: ReflectionData[];
      chat_id: number;
    }
  | { type: 'error'; detail: string };

export const streamChat = async (
  query: string,
  datasetId: number | undefined,
  sessionId: string | undefined,
  onEvent: (event: ChatStreamEvent) => void,
  signal?: AbortSignal
): Promise<void> => {
  const response = await fetch(`${API_URL}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      query,
      dataset_id: datasetId,
      session_id: sessionId,
    }),
    signal,
  });

  if (!response.ok || !response.body) {
    throw new Error(`Stream request failed (${response.status})`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let sawTerminalEvent = false;

  const emitPart = (part: string) => {
    const dataLines = part
      .split(/\r?\n/)
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trimStart());
    if (dataLines.length === 0) return;
    const jsonStr = dataLines.join('\n');
    let parsed: ChatStreamEvent;
    try {
      parsed = JSON.parse(jsonStr) as ChatStreamEvent;
    } catch {
      return;
    }
    if (parsed.type === 'done' || parsed.type === 'error') {
      sawTerminalEvent = true;
    }
    onEvent(parsed);
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() || '';

    for (const part of parts) {
      emitPart(part);
    }
  }

  if (buffer.trim()) {
    emitPart(buffer);
  }

  if (!sawTerminalEvent) {
    throw new Error('Stream ended unexpectedly before completion.');
  }
};

export const getStats = async () => {
  const res = await api.get('/stats');
  return res.data;
};

export const getDatasetSessions = async (datasetId: number): Promise<SessionSummary[]> => {
  const res = await api.get(`/datasets/${datasetId}/sessions`);
  return res.data;
};

export const createSession = async (datasetId: number): Promise<SessionSummary> => {
  const res = await api.post(`/datasets/${datasetId}/sessions`);
  return res.data;
};

export const deleteSession = async (sessionId: string) => {
  const res = await api.delete(`/sessions/${sessionId}`);
  return res.data;
};

export const renameSession = async (sessionId: string, title: string) => {
  const res = await api.put(`/sessions/${sessionId}`, { title });
  return res.data;
};

export const getSessionMessages = async (sessionId: string): Promise<SessionMessage[]> => {
  const res = await api.get(`/sessions/${sessionId}/messages`);
  return res.data;
};

export const getObservabilityData = async (): Promise<ObservabilityData> => {
  const res = await api.get('/observability');
  return res.data;
};
