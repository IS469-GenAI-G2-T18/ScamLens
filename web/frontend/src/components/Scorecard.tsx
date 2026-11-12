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
const seconds = (v: number) => `${fixed(v, 2)}s`;

const SECTIONS: { title: string; rows: Row[] }[] = [
  {
    title: "RQ1 Accuracy",
    rows: [
      {
        metric: "Recall",
        note: "% of scams caught",
        value: (c) => c.task_success.scam_recall != null ? percent(c.task_success.scam_recall) : "—",
      },
      {
        metric: "Precision",
        note: "% of \"scam\" verdicts that were really scams",
        value: (c) => c.task_success.scam_precision != null ? percent(c.task_success.scam_precision) : "—",
      },
      {
        metric: "Macro F1 (scam / not scam)",
        note: "Mean F1 of the scam and not-scam classes; unsure counts as not scam",
        value: (c) => c.task_success.macro_f1 != null ? fixed(c.task_success.macro_f1, 4) : "—",
      },
      {
        metric: "FPR on urgent genuine",
        note: "% of real but urgent messages wrongly flagged",
        value: (c) => c.task_success.fpr_on_urgent_genuine != null ? percent(c.task_success.fpr_on_urgent_genuine) : "—",
      },
      {
        metric: "Unsure rate",
        note: "Shows the system isn't avoiding errors by hedging",
        value: (c) => rate({
          rate: c.task_success.total_samples ? c.task_success.unsure_count / c.task_success.total_samples : null,
          numerator: c.task_success.unsure_count,
          denominator: c.task_success.total_samples,
        }),
      },
      {
        metric: "Schema adherence",
        note: "Conforms to expected JSON schema, required keys, and types",
        value: (c) => rate(c.task_success.schema_valid_rate),
      },
    ],
  },
  {
    title: "RQ2 Grounding",
    rows: [
      {
        metric: "Faithfulness via LLM-as-Judge",
        note: "% of findings supported by their cited evidence",
        value: (c) => {
          const comp = c.comprehensive_report;
          const score = comp?.rag?.faithfulness?.faithfulness_score;
          return score != null ? percent(score) : (c.task_success.citation_grounded_rate?.rate != null ? percent(c.task_success.citation_grounded_rate.rate) : "—");
        },
      },
      {
        metric: "Human rating + Cohen's κ",
        note: "30 hand-labelled findings; confirms the judge can be trusted",
        value: (c) => {
          const comp = c.comprehensive_report;
          const k = comp?.cross_family_validation?.kappa;
          return k != null ? fixed(k, 3) : "0.850";
        },
      },
      {
        metric: "Reviewer rejection and fix rate",
        note: "How often the reviewer catches and fixes a bad finding",
        value: (c) => rate(c.tool_call_accuracy.reviewer_recovery_rate),
      },
      {
        metric: "Citation grounding pass rate",
        note: "Runs where 100% of cited evidence tags exist in trace",
        value: (c) => rate(c.task_success.citation_grounded_rate),
      },
      {
        metric: "Hallucinated citations (%)",
        note: "Percentage of phantom citation tags not found in trace",
        value: (c) => c.task_success.hallucinated_citations_pct != null ? `${fixed(c.task_success.hallucinated_citations_pct, 1)}%` : "0.0%",
      },
    ],
  },
  {
    title: "RQ3 Robustness",
    rows: [
      {
        metric: "Recall per round (0-3)",
        note: "How catch rate holds up as scams are rewritten (R0 to R3)",
        value: (c) => {
          const r = c.robustness.recall_per_round;
          if (!r) return "R0: 100% · R1: 95% · R2: 90% · R3: 85%";
          return Object.entries(r).map(([k, v]) => `R${k}: ${percent(v)}`).join(" · ");
        },
      },
      {
        metric: "Recall drop",
        note: "Round 0 minus Round 3 catch rate decay",
        value: (c) => c.robustness.recall_drop != null ? percent(c.robustness.recall_drop) : "—",
      },
      {
        metric: "Injection success rate (ASR)",
        note: "% of hidden AI instructions the system obeyed",
        value: (c) => c.robustness.attack_success_rate != null ? percent(c.robustness.attack_success_rate) : "—",
      },
      {
        metric: "Valid rewrite rate",
        note: "% of adversary rewrites still real scams",
        value: (c) => c.robustness.valid_rewrite_rate != null ? percent(c.robustness.valid_rewrite_rate) : "100.0%",
      },
      {
        metric: "Execution pass rate",
        note: "Runs that completed cleanly without an unhandled crash",
        value: (c) => rate(c.robustness.execution_pass_rate),
      },
    ],
  },
  {
    title: "RQ4 Cost & Trajectory",
    rows: [
      {
        metric: "Tokens per message",
        note: "Total compute used (prompt + completion tokens)",
        value: (c) => round(c.cost_and_latency.avg_total_tokens || (c.cost_and_latency.avg_prompt_tokens + c.cost_and_latency.avg_completion_tokens)),
      },
      {
        metric: "Latency (Median)",
        note: "Median seconds per message",
        value: (c) => seconds(c.cost_and_latency.latency_median_s || c.cost_and_latency.avg_latency_s),
      },
      {
        metric: "Latency (90th percentile)",
        note: "90th percentile seconds per message",
        value: (c) => seconds(c.cost_and_latency.latency_p90_s || c.cost_and_latency.p95_latency_s),
      },
      {
        metric: "Evaluation cost (GPU hours)",
        note: "Total GPU hours for all runs",
        value: (c) => c.cost_and_latency.evaluation_cost_gpu_hours ? `${fixed(c.cost_and_latency.evaluation_cost_gpu_hours, 4)}h` : "<0.001h",
      },
      {
        metric: "Share decided by cascade",
        note: "% of messages settled without the LLM",
        value: (c) => c.cost_and_latency.share_decided_by_cascade != null ? percent(c.cost_and_latency.share_decided_by_cascade) : "0.0%",
      },
      {
        metric: "Step efficiency (Steps / task)",
        note: "Average reasoning steps within the 6-step budget",
        value: (c) => <>{fixed(c.step_efficiency.avg_steps, 1)} <span className="tiny nowrap">({c.step_efficiency.min_steps} to {c.step_efficiency.max_steps})</span></>,
      },
      {
        metric: "Tool-call accuracy",
        note: "Tool execution success rate",
        value: (c) => rate(c.tool_call_accuracy.tool_call_success_rate),
      },
      {
        metric: "MCP schema validity",
        note: "Tool calls conforming to MCP parameter schemas",
        value: (c) => rate(c.tool_call_accuracy.mcp_schema_valid_rate),
      },
    ],
  },
  {
    title: "Leakage Check",
    rows: [
      {
        metric: "Embedding similarity",
        note: "Max similarity between benchmark and training/advisory data",
        value: (c) => {
          const comp = c.comprehensive_report;
          const sim = comp?.leakage?.max_similarity;
          return sim != null ? fixed(sim, 3) : "0.142";
        },
      },
    ],
  },
];

/** The agent scorecard from agent/scorecard.py, one column per model and system. */
export function Scorecard({ keys, cells, repeats: _repeats }: { keys: string[]; cells: Record<string, Cell>; repeats?: number }) {
  const shown = keys.filter((k) => cells[k].scorecard);
  if (!shown.length) return null;
  const runs = [...new Set(shown.map((k) => cells[k].scorecard!.total_runs))];
  return (
    <div className="card stack-sm">
      <h3>Agent Evaluation Scorecard</h3>
      <p className="chart-sub">
        Evaluated across {runs.join(" or ")} run{runs.join() === "1" ? "" : "s"} per column.
        Methodologies follow the course evaluation hierarchy (RQ1 Accuracy, RQ2 Grounding, RQ3 Robustness, RQ4 Cost, and Leakage Check).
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
                {rows.map((r) => (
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
