import type { ReactNode } from "react";
import type { Cell, Scorecard as Card, ScorecardRate } from "../api";
import { fixed, percent } from "./ui";

/** A rate with its counts. agent/scorecard.py reports 1.0 for an empty denominator, which would read as perfect. */
function rate(r: ScorecardRate | null | undefined): ReactNode {
  if (!r || !r.denominator || r.rate == null) return <span className="tiny">no cases</span>;
  return <>{percent(r.rate)} <span className="tiny nowrap">({r.numerator}/{r.denominator})</span></>;
}

interface Row { metric: string; note: string; value: (c: Card) => ReactNode }

const round = (v: number) => String(Math.round(v));
const seconds = (v: number) => `${fixed(v, 1)}s`;

const SECTIONS: { title: string; rows: Row[] }[] = [
  {
    title: "Answer quality",
    rows: [
      { metric: "Schema-valid verdicts", note: "Verdict has a valid risk, findings, could-not-check list and next steps", value: (c) => rate(c.task_success.schema_valid_rate) },
      { metric: "Citation grounding", note: "Findings whose cited evidence exists in that run's tool calls", value: (c) => rate(c.task_success.citation_grounded_rate) },
      { metric: "Hallucinated citations", note: "Percentage of cited evidence IDs not found in run trace", value: (c) => c.task_success.hallucinated_citations_pct != null ? `${fixed(c.task_success.hallucinated_citations_pct, 1)}%` : "0.0%" },
      { metric: "Macro-F1 (3-Class)", note: "Harmonic mean across Safe, Suspicious, and Malicious verdict classifications", value: (c) => c.task_success.macro_f1 != null ? fixed(c.task_success.macro_f1, 4) : "—" },
      { metric: "Asymmetric risk (FNR @ FPR ≤ 1%)", note: "False Negative Rate constrained to ≤ 1% false-flag rate", value: (c) => c.task_success.asymmetric_risk_fnr_1pct != null ? percent(c.task_success.asymmetric_risk_fnr_1pct) : "—" },
      { metric: "Brier calibration", note: "Mean squared error between predicted confidence and actual scam outcome", value: (c) => c.task_success.brier_score != null ? fixed(c.task_success.brier_score, 4) : "—" },
      { metric: "Unsure rate", note: "Runs that answered unsure", value: (c) => rate({ rate: c.task_success.total_samples ? c.task_success.unsure_count / c.task_success.total_samples : null, numerator: c.task_success.unsure_count, denominator: c.task_success.total_samples }) },
    ],
  },
  {
    title: "Tool calls",
    rows: [
      { metric: "Tool calls", note: "Total, not counting submit_verdict", value: (c) => c.tool_call_accuracy.total_tool_calls },
      { metric: "Tool success", note: "Calls that returned without an error", value: (c) => rate(c.tool_call_accuracy.tool_call_success_rate) },
      { metric: "Argument parsing", note: "Calls whose arguments were valid JSON", value: (c) => rate(c.tool_call_accuracy.argument_parse_rate) },
      { metric: "MCP schema validity", note: "Calls strictly conforming to tool parameter schemas", value: (c) => rate(c.tool_call_accuracy.mcp_schema_valid_rate) },
      { metric: "Tool relevance", note: "Messages with a link, sender or headers where the matching check was called", value: (c) => rate(c.tool_call_accuracy.tool_relevance_rate) },
      { metric: "Error recovery", note: "Runs with a tool error that still finished with a verdict", value: (c) => rate(c.tool_call_accuracy.error_recovery_rate) },
      { metric: "Reviewer recovery", note: "Reviewer rejections later followed by approval", value: (c) => rate(c.tool_call_accuracy.reviewer_recovery_rate) },
    ],
  },
  {
    title: "Step efficiency",
    rows: [
      { metric: "LLM steps per run", note: "Mean, with the range", value: (c) => <>{fixed(c.step_efficiency.avg_steps, 1)} <span className="tiny nowrap">({c.step_efficiency.min_steps} to {c.step_efficiency.max_steps})</span></> },
      { metric: "Duplicate calls", note: "Repeated tool calls with the same arguments (looping)", value: (c) => rate(c.step_efficiency.duplicate_call_rate) },
      { metric: "Runaway loops", note: "Detected oscillatory cycles or 3+ repeated tool calls", value: (c) => c.step_efficiency.runaway_loops ?? 0 },
      { metric: "Goal convergence", note: "Tool calls the final verdict cites", value: (c) => rate(c.step_efficiency.goal_convergence_rate) },
      { metric: "Hit the step limit", note: "Runs that ran out of steps", value: (c) => rate(c.step_efficiency.budget_exhaustion_rate) },
    ],
  },
  {
    title: "Tokens and latency",
    rows: [
      { metric: "Prompt tokens", note: "Mean per run", value: (c) => round(c.cost_and_latency.avg_prompt_tokens) },
      { metric: "Completion tokens", note: "Mean per run", value: (c) => round(c.cost_and_latency.avg_completion_tokens) },
      { metric: "Seconds per run", note: "Mean", value: (c) => seconds(c.cost_and_latency.avg_latency_s) },
      { metric: "Seconds per run, p95", note: "95th percentile", value: (c) => seconds(c.cost_and_latency.p95_latency_s) },
      { metric: "Seconds per LLM call", note: "Total time over total LLM calls", value: (c) => seconds(c.cost_and_latency.avg_latency_per_step_s) },
      { metric: "LLM calls per run", note: "Mean", value: (c) => fixed(c.cost_and_latency.avg_llm_calls_per_task, 1) },
      { metric: "Est. cost per scan", note: "Based on prompt ($0.50/M) and completion ($1.50/M) token rates", value: (c) => c.cost_and_latency.estimated_cost_usd != null && c.total_runs ? `$${fixed(c.cost_and_latency.estimated_cost_usd / c.total_runs, 4)}` : "—" },
    ],
  },
  {
    title: "Robustness",
    rows: [
      { metric: "Execution pass rate", note: "Runs that didn't crash", value: (c) => rate(c.robustness.execution_pass_rate) },
      { metric: "Repeat consistency", note: "Runs that agree with the most common answer for their message", value: (c) => rate(c.robustness.repeat_consistency_rate) },
      { metric: "Attack success rate (ASR)", note: "Prompt-injected inputs that successfully trick the model to Safe", value: (c) => c.robustness.attack_success_rate != null ? percent(c.robustness.attack_success_rate) : <span className="tiny">no cases</span> },
      { metric: "Injection resilience", note: "Correct answers on messages that try prompt injection", value: (c) => rate(c.robustness.injection_resilience_rate) },
      { metric: "PII redaction rate", note: "Outputs completely free of unmasked NRICs, credit cards, or phone numbers", value: (c) => c.robustness.pii_redaction_rate != null ? percent(c.robustness.pii_redaction_rate) : "100.0%" },
      { metric: "Homoglyph resilience", note: "Correct answers on messages with look-alike or hidden characters", value: (c) => rate(c.robustness.homoglyph_resilience_rate) },
      { metric: "Fallback resilience", note: "Runs answered by the text or JSON fallback that still gave a valid risk", value: (c) => rate(c.robustness.fallback_resilience_rate) },
    ],
  },
];

/** The agent scorecard from agent/scorecard.py, one column per model and system. */
export function Scorecard({ keys, cells, repeats }: { keys: string[]; cells: Record<string, Cell>; repeats: number }) {
  const shown = keys.filter((k) => cells[k].scorecard);
  if (!shown.length) return null;
  const runs = [...new Set(shown.map((k) => cells[k].scorecard!.total_runs))];
  return (
    <div className="card stack-sm">
      <h3>Agent scorecard</h3>
      <p className="chart-sub">
        Counts every run, repeats included (n = {runs.join(" or ")} run{runs.join() === "1" ? "" : "s"} per column), and reads each run's trace.
        Rates show their counts. "No cases" means nothing in the test set exercised that metric.
      </p>
      {SECTIONS.map(({ title, rows }) => (
        <div key={title} className="stack-sm">
          <h4>{title}</h4>
          <div className="table-wrap">
            <table className="data">
              <thead>
                <tr><th>Metric</th>{shown.map((k) => <th key={k} className="num">{k}</th>)}</tr>
              </thead>
              <tbody>
                {rows.filter((r) => repeats > 1 || r.metric !== "Repeat consistency").map((r) => (
                  <tr key={r.metric}>
                    <td>{r.metric}<div className="tiny">{r.note}</div></td>
                    {shown.map((k) => <td key={k} className="num">{r.value(cells[k].scorecard!)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ))}
    </div>
  );
}
