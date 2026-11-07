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
      { metric: "Unsure rate", note: "Runs that answered unsure", value: (c) => rate({ rate: c.task_success.total_samples ? c.task_success.unsure_count / c.task_success.total_samples : null, numerator: c.task_success.unsure_count, denominator: c.task_success.total_samples }) },
    ],
  },
  {
    title: "Tool calls",
    rows: [
      { metric: "Tool calls", note: "Total, not counting submit_verdict", value: (c) => c.tool_call_accuracy.total_tool_calls },
      { metric: "Tool success", note: "Calls that returned without an error", value: (c) => rate(c.tool_call_accuracy.tool_call_success_rate) },
      { metric: "Argument parsing", note: "Calls whose arguments were valid JSON", value: (c) => rate(c.tool_call_accuracy.argument_parse_rate) },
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
    ],
  },
  {
    title: "Robustness",
    rows: [
      { metric: "Execution pass rate", note: "Runs that didn't crash", value: (c) => rate(c.robustness.execution_pass_rate) },
      { metric: "Repeat consistency", note: "Runs that agree with the most common answer for their message", value: (c) => rate(c.robustness.repeat_consistency_rate) },
      { metric: "Injection resilience", note: "Correct answers on messages that try prompt injection", value: (c) => rate(c.robustness.injection_resilience_rate) },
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
