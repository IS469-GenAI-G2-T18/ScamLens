/** Calls to the Python server. Live data arrives as Server-Sent Events. */

export class ApiError extends Error {
  status: number;
  data: Record<string, unknown>;
  constructor(message: string, status: number, data: Record<string, unknown>) {
    super(message);
    this.status = status;
    this.data = data;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, init);
  const text = await response.text();
  let data: Record<string, unknown> = {};
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { detail: text };
  }
  if (!response.ok) {
    throw new ApiError(String(data.detail ?? `Request failed (${response.status})`), response.status, data);
  }
  return data as T;
}

export const get = <T,>(path: string) => request<T>(path);

export const post = <T,>(path: string, body?: unknown, method = "POST") =>
  request<T>(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });

/** The raw file is the request body, so the server needs no form parser. */
export const postFile = <T,>(path: string, file: File) => request<T>(path, { method: "POST", body: file });

export interface JobEvent {
  type: string;
  t?: number;
  data: any; // eslint-disable-line @typescript-eslint/no-explicit-any
}

/** Every event of a background job so far, then new ones. Returns a function that stops listening. */
export function followJob(id: string, onEvent: (event: JobEvent) => void): () => void {
  const source = new EventSource(`/api/jobs/${id}/events`);
  source.onmessage = (message) => {
    const event = JSON.parse(message.data) as JobEvent;
    onEvent(event);
    if (event.type === "end") source.close();
  };
  // The browser retries a dropped stream by itself. CLOSED means it gave up, such as after a server restart.
  source.onerror = () => {
    if (source.readyState === EventSource.CLOSED) {
      onEvent({ type: "end", data: { status: "failed", error: "Lost contact with the app server. Is it still running?" } });
    }
  };
  return () => source.close();
}

export interface Rate {
  value: number | null;
  low: number | null;
  high: number | null;
  n: number;
}

export interface ScamMetrics {
  n: number;
  accuracy: Rate;
  precision: Rate;
  recall: Rate;
  f1: number | null;
  unreadable: number;
  confusion: Record<string, Record<string, number>>;
}

export interface Cell extends ScamMetrics {
  model: string;
  system: string;
  runs: number;
  errors: number;
  finished: number;
  accuracy_per_repeat: (number | null)[];
  tool_calls: number | null;
  tokens: number | null;
  latency_s: number | null;
  verdict_via: Record<string, number>;
  tools_used: Record<string, number>;
  review_approval: Rate;
}

export interface Comparison {
  id: string;
  status: string;
  created: string;
  error: string | null;
  test_set: { name: string; messages: number };
  config: { models: string[]; systems: string[]; repeats: number; disabled_tools: string[]; tool_mode: string };
  warnings: string[];
  cells: Record<string, Cell>;
  examples: Example[];
}

export interface Example {
  id: string;
  text: string;
  label: string | null; // null: compared but not scored
  channel: string;
  sender: string | null;
  disagree: boolean;
  has_error: boolean;
  runs: { model: string; system: string; repeat: number; risk: string; error: string | null; run_id: string; verdict_via: string | null }[];
}

export interface MetricRow {
  step: number;
  total_steps?: number;
  epoch?: number | null;
  time?: number;
  loss?: number;
  learning_rate?: number;
  grad_norm?: number;
  val_loss?: number;
}

export interface Run {
  name: string;
  state: string;
  job: { id: string; state: string; elapsed: string; limit: string; node: string; reason: string } | null;
  metrics: Record<string, number | string> | null;
  params: Record<string, number | string | null> | null;
}

export interface ServerState {
  state: string;
  job_id?: string;
  node?: string;
  elapsed?: string;
  limit?: string;
  reason?: string;
  error?: string;
  base_url?: string;
  models?: { id: string; parent: string | null }[];
  model?: string;          // base model, read from the job's log
  tool_parser?: string;
  thinking_off?: boolean;
}

export interface Status {
  cluster: { connected: boolean; dropped: boolean; user: string | null; host: string | null };
  server: ServerState;
  selected_model: string | null;
}

export interface Models {
  models: { id: string; parent: string | null }[];
  reachable: boolean;
  selected: string | null;
  base_url: string;
  source: string;
}
