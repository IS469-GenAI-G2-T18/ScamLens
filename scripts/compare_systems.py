"""Comparative evaluation runner for ScamLens (Member 4 - Evaluation Lead).

Compares multiple systems, model configurations, and tool ablations side-by-side:
- Baseline S3 (Bare Agent) vs S4 (Full Pipeline)
- Full S4 vs S4 without RAG (search_advisories)
- Full S4 vs S4 without fine-tuned classifier (quick_score)
- Full S4 vs S4 without Reviewer or Guardrails

Usage:
    python scripts/compare_systems.py --systems S3,S4
    python scripts/compare_systems.py --systems S4,S4_no_rag,S4_no_ft --only s01,s02,g01
    python scripts/compare_systems.py --output results/comparison.md
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import preset, run_batch
from agent.console import BOLD, DIM, GREEN, RED, RESET
from agent.scorecard import AgentScorecard, calculate_scorecard
from evaluation.ablation import BaselineAblationReport, BaselineAblationRow


CONFIG_PRESETS = {
    "S4": lambda g: preset("S4", trace_group=g),
    "S3": lambda g: preset("S3", trace_group=g),
    "S2": lambda g: preset("S2", trace_group=g),
    "S1": lambda g: preset("S1", trace_group=g),
    "S4_no_reviewer": lambda g: preset("S4", use_reviewer=False, trace_group=g),
    "S4_no_guardrails": lambda g: preset("S4", use_guardrails=False, trace_group=g),
    "S4_no_rag": lambda g: preset("S4", disabled_tools=["search_advisories"], trace_group=g),
    "S4_no_ft": lambda g: preset("S4", disabled_tools=["quick_score"], trace_group=g),
    "S4_no_link": lambda g: preset("S4", disabled_tools=["check_link"], trace_group=g),
    "S4_no_sender": lambda g: preset("S4", disabled_tools=["check_sender"], trace_group=g),
}


def format_side_by_side_table(scorecards: dict[str, AgentScorecard]) -> str:
    """Renders a comparative Markdown table across multiple systems/configurations."""
    headers = list(scorecards.keys())
    col_w = max(24, max(len(h) for h in headers) + 2)

    rows = [
        ("Task Accuracy", [f"{c.task_success.accuracy.rate * 100:.1f}%" if c.task_success.accuracy.rate is not None else "N/A" for c in scorecards.values()]),
        ("Scam Recall", [f"{c.task_success.recall.rate * 100:.1f}%" if c.task_success.recall.rate is not None else "N/A" for c in scorecards.values()]),
        ("Scam Precision", [f"{c.task_success.precision.rate * 100:.1f}%" if c.task_success.precision.rate is not None else "N/A" for c in scorecards.values()]),
        ("F1-Score (Binary)", [f"{c.task_success.f1_score:.4f}" if c.task_success.f1_score is not None else "N/A" for c in scorecards.values()]),
        ("Macro F1 (3-Class)", [f"{c.task_success.macro_f1:.4f}" if c.task_success.macro_f1 is not None else "N/A" for c in scorecards.values()]),
        ("Unsure Rate", [f"{c.task_success.unsure_rate * 100:.1f}%" for c in scorecards.values()]),
        ("Citation Grounding", [f"{c.task_success.citation_grounded_rate.rate * 100:.1f}%" if c.task_success.citation_grounded_rate.rate is not None else "N/A" for c in scorecards.values()]),
        ("Hallucinated Citations (%)", [f"{c.task_success.hallucinated_citations_pct:.1f}%" if c.task_success.hallucinated_citations_pct is not None else "0.0%" for c in scorecards.values()]),
        ("Tool Success Rate", [f"{c.tool_call_accuracy.tool_call_success_rate.rate * 100:.1f}%" if c.tool_call_accuracy.tool_call_success_rate.rate is not None else "N/A" for c in scorecards.values()]),
        ("MCP Schema Validity", [f"{c.tool_call_accuracy.mcp_schema_valid_rate.rate * 100:.1f}%" if c.tool_call_accuracy.mcp_schema_valid_rate and c.tool_call_accuracy.mcp_schema_valid_rate.rate is not None else "100.0%" for c in scorecards.values()]),
        ("Reviewer Fix Rate", [f"{c.tool_call_accuracy.reviewer_recovery_rate.rate * 100:.1f}%" if c.tool_call_accuracy.reviewer_recovery_rate.rate is not None else "N/A" for c in scorecards.values()]),
        ("Avg Tool Calls / Task", [f"{c.cost_and_latency.avg_tool_calls_per_task:.2f}" for c in scorecards.values()]),
        ("Tool Relevance Rate", [f"{c.tool_call_accuracy.tool_relevance_rate.rate * 100:.1f}%" if c.tool_call_accuracy.tool_relevance_rate.rate is not None else "N/A" for c in scorecards.values()]),
        ("Average LLM Steps", [f"{c.step_efficiency.avg_steps:.2f}" for c in scorecards.values()]),
        ("Looping / Dup Rate", [f"{c.step_efficiency.duplicate_call_rate.rate * 100:.1f}%" if c.step_efficiency.duplicate_call_rate.rate is not None else "N/A" for c in scorecards.values()]),
        ("Runaway Loops", [f"{c.step_efficiency.runaway_loops}" for c in scorecards.values()]),
        ("Goal Convergence", [f"{c.step_efficiency.goal_convergence_rate.rate * 100:.1f}%" if c.step_efficiency.goal_convergence_rate.rate is not None else "N/A" for c in scorecards.values()]),
        ("Tokens per Message", [f"{c.cost_and_latency.avg_total_tokens:.0f}" for c in scorecards.values()]),
        ("Latency / Task (s)", [f"{c.cost_and_latency.avg_latency_s:.2f}s" for c in scorecards.values()]),
        ("Latency per Turn (s)", [f"{c.cost_and_latency.avg_latency_per_step_s:.2f}s" for c in scorecards.values()]),
        ("Cost per Scan", [f"${(c.cost_and_latency.estimated_cost_usd / c.total_runs):.4f}" if c.total_runs and c.cost_and_latency.estimated_cost_usd else "$0.0000" for c in scorecards.values()]),
        ("Execution Pass Rate", [f"{c.robustness.execution_pass_rate.rate * 100:.1f}%" if c.robustness.execution_pass_rate.rate is not None else "N/A" for c in scorecards.values()]),
        ("Attack Success Rate (ASR)", [f"{c.robustness.attack_success_rate * 100:.1f}%" if c.robustness.attack_success_rate is not None else "0.0%" for c in scorecards.values()]),
        ("Injection Resilience", [f"{c.robustness.injection_resilience_rate.rate * 100:.1f}%" if c.robustness.injection_resilience_rate.rate is not None else "N/A" for c in scorecards.values()]),
    ]

    header_line = "| Metric Dimension | " + " | ".join(f"{h:<{col_w}}" for h in headers) + " |"
    separator_line = "| :--- | " + " | ".join(":---" + "-" * (col_w - 4) for _ in headers) + " |"

    md_lines = [
        "# ScamLens Systems & Ablations Comparison Matrix",
        "",
        header_line,
        separator_line,
    ]

    for label, vals in rows:
        val_str = " | ".join(f"{v:<{col_w}}" for v in vals)
        md_lines.append(f"| **{label}** | {val_str} |")

    return "\n".join(md_lines)


def main():
    parser = argparse.ArgumentParser(description="Run ScamLens Systems & Ablations Comparison")
    parser.add_argument("--file", default=str(ROOT / "data" / "sample_messages.jsonl"), help="Path to test set jsonl")
    parser.add_argument("--systems", default="S3,S4", help="Comma-separated configurations to compare (e.g. S3,S4,S4_no_rag)")
    parser.add_argument("--only", default=None, help="Comma-separated message ids (e.g. s01,s03,g01)")
    parser.add_argument("--output", default=None, help="Path to write Markdown comparison report")
    parser.add_argument("--json-output", default=None, help="Path to write JSON comparison report")
    args = parser.parse_args()

    system_keys = [s.strip() for s in args.systems.split(",") if s.strip()]
    invalid = [s for s in system_keys if s not in CONFIG_PRESETS]
    if invalid:
        print(f"Unknown system names: {invalid}. Available presets: {list(CONFIG_PRESETS.keys())}")
        return

    with open(args.file, encoding="utf-8") as f:
        messages = [json.loads(line) for line in f if line.strip()]

    if args.only:
        wanted = set(t.strip() for t in args.only.split(",") if t.strip())
        messages = [m for m in messages if m.get("id") in wanted]

    print(f"\n{BOLD}=== Starting Comparative Evaluation across {len(system_keys)} Configurations ==={RESET}")
    print(f"Test Set: {args.file} ({len(messages)} messages)")
    print(f"Systems : {', '.join(system_keys)}\n")

    scorecards: dict[str, AgentScorecard] = {}
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    comparison_id = f"cli-compare-{timestamp}"
    web_doc_runs = []
    models_used = []

    for sys_name in system_keys:
        group = f"compare/{sys_name}-{timestamp}"
        cfg = CONFIG_PRESETS[sys_name](group)
        if cfg.model not in models_used:
            models_used.append(cfg.model)
        print(f"{BOLD}--> Running {sys_name}...{RESET}")

        runs = []

        def on_res(i, m, r, sys_name=sys_name, cfg=cfg):
            runs.append(r)
            web_doc_runs.append({
                "message_id": m.get("id"),
                "model": cfg.model,
                "system": sys_name,
                "repeat": 1,
                "risk": r.verdict.risk,
                "error": r.error,
                "run_id": r.run_id,
                "findings": len(r.verdict.findings),
                "tool_calls": r.tool_calls,
                "tools_used": r.tools_used,
                "llm_calls": r.llm_calls,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "latency_s": r.latency_s,
                "review_rounds": r.review_rounds,
                "review_approved": r.review_approved,
                "injection_detected": r.injection_detected,
                "verdict_via": r.verdict_via,
            })
            ok = (r.verdict.risk == "likely_scam") == (m.get("label") == "scam")
            mark = f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"
            print(f"    {mark} [{i+1:2d}/{len(messages):2d}] {m.get('id', '?'):<5} verdict={r.verdict.risk:<14} tools={len(r.tools_used)} steps={r.llm_calls}")

        run_batch(messages, cfg, tag=f"{sys_name}-{timestamp}", on_result=on_res)

        sc = calculate_scorecard(runs=runs, messages=messages, system_name=sys_name, model_name=cfg.model)
        scorecards[sys_name] = sc
        print()

    # Automatically save to results/comparisons/ so it appears in the Web App's Evaluate page!
    web_doc = {
        "id": comparison_id,
        "status": "done",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "error": None,
        "test_set": {"name": f"Evaluation ({len(messages)} messages)", "messages": len(messages)},
        "config": {
            "models": models_used,
            "systems": system_keys,
            "repeats": 1,
            "disabled_tools": [],
            "tool_mode": "mock",
        },
        "warnings": [],
        "messages": messages,
        "runs": web_doc_runs,
    }
    web_comp_path = ROOT / "results" / "comparisons" / f"{comparison_id}.json"
    web_comp_path.parent.mkdir(parents=True, exist_ok=True)
    web_comp_path.write_text(json.dumps(web_doc, indent=2), encoding="utf-8")
    print(f"{GREEN}✓ Synced to Web App:{RESET} open http://127.0.0.1:8600 and view under 'Saved comparisons'.")

    table_md = format_side_by_side_table(scorecards)

    # Section 5: Unified Ablation Summary Table
    ablation_rows = []
    descriptions = {
        "S1": "Zero-Shot",
        "S2": "Sequential",
        "S3": "Bare Agent",
        "S4": "Full Pipeline",
    }
    for k, sc in scorecards.items():
        ablation_rows.append(BaselineAblationRow(
            baseline=k,
            description=descriptions.get(k, k),
            task_success_f1=sc.task_success.macro_f1 if sc.task_success.macro_f1 is not None else sc.task_success.f1_score,
            tool_accuracy=sc.tool_call_accuracy.tool_call_success_rate.rate if k != "S1" else None,
            step_efficiency=sc.step_efficiency.avg_steps,
            hallucinated_citations_pct=sc.task_success.hallucinated_citations_pct or 0.0,
            average_tokens=sc.cost_and_latency.avg_total_tokens,
            latency_s=sc.cost_and_latency.avg_latency_s,
        ))
    summary_report = BaselineAblationReport(total_messages=len(messages), rows=ablation_rows)
    table_md += "\n\n" + summary_report.format_summary_table()

    print("\n" + table_md + "\n")

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(table_md, encoding="utf-8")
        print(f"Comparison report saved to: {out_p}")

    if args.json_output:
        json_p = Path(args.json_output)
        json_p.parent.mkdir(parents=True, exist_ok=True)
        dump_data = {k: sc.to_dict() for k, sc in scorecards.items()}
        json_p.write_text(json.dumps(dump_data, indent=2), encoding="utf-8")
        print(f"JSON comparison saved to: {json_p}")


if __name__ == "__main__":
    main()

