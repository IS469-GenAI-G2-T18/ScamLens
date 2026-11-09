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
  scorecard: Scorecard | null;
}

/** A rate from agent/scorecard.py. It reports 1.0 when the denominator is 0, so check the denominator first. */
export interface ScorecardRate {
  rate: number | null;
  numerator: number;
  denominator: number;
}

/** The fields of agent/scorecard.py's AgentScorecard.to_dict() that the Evaluate page shows. */
export interface Scorecard {
  total_runs: number;
  task_success: {
    total_samples: number;
    unsure_count: number;
    unsure_rate?: number;
    schema_valid_rate: ScorecardRate;
    citation_grounded_rate: ScorecardRate;
    macro_f1?: number | null;
    scam_recall?: number | null;
    scam_precision?: number | null;
    fpr_on_urgent_genuine?: number | null;
    hallucinated_citations_pct?: number | null;
  };
  tool_call_accuracy: {
    total_tool_calls: number;
    tool_call_success_rate: ScorecardRate;
    argument_parse_rate: ScorecardRate;
    tool_relevance_rate: ScorecardRate;
    error_recovery_rate: ScorecardRate;
    reviewer_rejections?: number;
    reviewer_recoveries?: number;
    reviewer_recovery_rate: ScorecardRate;
    mcp_schema_valid_rate?: ScorecardRate | null;
  };
  step_efficiency: {
    avg_steps: number;
    min_steps: number;
    max_steps: number;
    duplicate_call_rate: ScorecardRate;
    goal_convergence_rate: ScorecardRate;
    budget_exhaustion_rate: ScorecardRate;
  };
  cost_and_latency: {
    avg_prompt_tokens: number;
    avg_completion_tokens: number;
    avg_total_tokens: number;
    avg_latency_s: number;
    latency_median_s?: number;
    latency_p90_s?: number;
    p95_latency_s: number;
    avg_latency_per_step_s: number;
    avg_llm_calls_per_task: number;
    evaluation_cost_gpu_hours?: number;
    share_decided_by_cascade?: number;
  };
  robustness: {
    execution_pass_rate: ScorecardRate;
    attack_success_rate?: number | null;
    recall_drop?: number | null;
    valid_rewrite_rate?: number | null;
    recall_per_round?: Record<string, number> | null;
  };
  comprehensive_report?: any;
}

export interface Comparison {
  id: string;
  name?: string | null;
  status: string;
  created: string;
  error: string | null;
  test_set: { name: string; messages: number };
  config: { models: string[]; systems: string[]; repeats: number; disabled_tools: string[]; tool_mode: string };
  warnings: string[];
  cells: Record<string, Cell>;
  examples: Example[];
  sources?: number; // set on several saved comparisons combined into one
}

export interface Example {
  id: string;
  text: string;
  label: string | null; // null: compared but not scored
  channel: string;
  sender: string | null;
  disagree: boolean;
  has_error: boolean;
  runs: { cell: string; model: string; system: string; repeat: number; risk: string; error: string | null; run_id: string; verdict_via: string | null }[];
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
  val_f1?: number;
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

export interface QsLive {
  kind: "bert" | "tfidf" | "builtin";
  name: string | null;
  label: string;
  activated_at: number | null;
  override: string | null;
  can_undo: boolean;
}

export interface QsRun {
  name: string;
  kind: "bert" | "tfidf";
  state: string;
  job: Run["job"];
  params: Record<string, number | string | null> | null;
  metrics: Record<string, unknown> | null;
  files: string[] | null;
  test_file: string | null;
  error: string | null;
  downloaded: boolean;
  downloading: boolean;
  live: boolean;
  summary: { accuracy: Rate; f1: number | null; false_positives: { count: number; of: number } } | null;
}

export interface QsMetrics extends ScamMetrics {
  false_positives: { count: number; of: number };
}

export interface QsCompare {
  status: string;
  reason?: string;
  error?: string;
  source?: string;
  rows?: number;
  warnings?: string[];
  live_model?: string | null;
  threshold?: number;
  candidate?: QsMetrics;
  live?: QsMetrics | null;
  models?: { role: "candidate" | "live" | "previous" | "baseline"; label: string; model: string | null; metrics: QsMetrics }[];
}
