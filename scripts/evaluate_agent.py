"""Command-line runner for the Agent Evaluation Scorecard (Member 4 - Evaluation Lead).

Executes evaluation across a benchmark dataset and computes the 5 scorecard metrics:
1. Task Success
2. Tool-Call Accuracy
3. Step Efficiency
4. Cost & Latency
5. Robustness

Usage:
    python scripts/evaluate_agent.py
    python scripts/evaluate_agent.py --file data/sample_messages.jsonl --system S4
    python scripts/evaluate_agent.py --system S3 --output results/eval_S3.json
    python scripts/evaluate_agent.py --repeats 3 --system S4
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import preset, run_batch
from agent.console import BOLD, DIM, GREEN, RED, RESET, print_event
from agent.scorecard import calculate_scorecard, format_scorecard_markdown


def main():
    parser = argparse.ArgumentParser(description="Run ScamLens Agent Evaluation Scorecard")
    parser.add_argument("--file", default=str(ROOT / "data" / "sample_messages.jsonl"), help="Path to test set jsonl")
    parser.add_argument("--system", default="S4", choices=["S1", "S2", "S3", "S4"], help="System preset: S1 (zero-shot), S2 (sequential), S3 (bare agent), or S4 (full)")
    parser.add_argument("--repeats", type=int, default=1, help="Number of evaluation repeats per message")
    parser.add_argument("--disabled-tools", default="", help="Comma-separated disabled tools (ablation)")
    parser.add_argument("--only", default=None, help="Comma-separated message ids (e.g. s01,g01)")
    parser.add_argument("--tag", default=None, help="Run tag for trace organization")
    parser.add_argument("--output", default=None, help="Path to write JSON scorecard report")
    parser.add_argument("--markdown-output", default=None, help="Path to write Markdown scorecard report")
    parser.add_argument("--run-judge", action="store_true", help="Execute LLM-as-a-judge evaluation with bias controls")
    parser.add_argument("--judge-model", default=None,
                        help="Judge model id, ideally from a different family than the agent's. Without it, "
                             "--run-judge uses the offline mock judge, whose scores are placeholders")
    parser.add_argument("--judge-base-url", default=None, help="Judge server (default: the agent's LLM_BASE_URL)")
    parser.add_argument("--judge-api-key", default=None, help="Judge API key (default: the agent's LLM_API_KEY)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print live agent trace events")
    args = parser.parse_args()

    tag = args.tag or time.strftime("eval-%H%M%S")
    group = f"eval/{args.system}-{tag}"

    with open(args.file, encoding="utf-8") as f:
        messages = [json.loads(line) for line in f if line.strip()]

    if args.only:
        wanted = set(t.strip() for t in args.only.split(",") if t.strip())
        messages = [m for m in messages if m.get("id") in wanted]
        if not messages:
            print(f"No messages matched --only {args.only}")
            return

    disabled = [t.strip() for t in args.disabled_tools.split(",") if t.strip()]
    cfg = preset(args.system, disabled_tools=disabled, trace_group=group)

    # Expand repeats if requested
    eval_messages = []
    for rep in range(1, args.repeats + 1):
        for m in messages:
            item = dict(m)
            if args.repeats > 1:
                item["_repeat"] = rep
            eval_messages.append(item)

    total = len(eval_messages)
    print(f"\n{BOLD}=== Starting Agent Evaluation Scorecard ==={RESET}")
    print(f"Dataset   : {args.file} ({len(messages)} messages, {args.repeats} repeats -> {total} total runs)")
    print(f"System    : {args.system} (disabled tools: {disabled or 'none'})")
    print(f"Traces    : traces/{group}/\n")

    runs = []

    def on_result(i, m, r):
        runs.append(r)
        ok = (r.verdict.risk == "likely_scam") == (m.get("label") == "scam")
        mark = f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"
        rep_info = f" [rep {m.get('_repeat')}]" if "_repeat" in m else ""
        print(
            f"{mark} [{i + 1:2d}/{total:2d}] {m.get('id', '?'):<5}{rep_info:<9} "
            f"truth={m.get('label', '?'):<8} verdict={r.verdict.risk:<14} "
            f"tools={','.join(r.tools_used)[:30]:<30} steps={r.llm_calls} "
            f"tok={r.prompt_tokens + r.completion_tokens:>5} {r.latency_s:>5.1f}s"
        )
        if args.verbose:
            print(f"{DIM}{'─' * 80}{RESET}")

    # One batch per repeat, each with its own run-id tag: the same message id with the same tag would write every
    # repeat to one trace file, and only the last repeat's trace would survive.
    done = 0
    for rep in range(1, args.repeats + 1):
        batch = [m for m in eval_messages if m.get("_repeat", 1) == rep]
        suffix = f"-r{rep}" if args.repeats > 1 else ""
        run_batch(
            batch,
            cfg,
            tag=f"{args.system}-{tag}{suffix}",
            on_event=print_event if args.verbose else None,
            on_result=lambda i, m, r, offset=done: on_result(offset + i, m, r),
        )
        done += len(batch)

    print(f"\n{BOLD}=== Computing Scorecard Metrics ==={RESET}")
    scorecard = calculate_scorecard(
        runs=runs,
        messages=messages,
        system_name=args.system,
        model_name=cfg.model,
    )

    if args.run_judge:
        import asyncio
        from evaluation.engine import EvaluationEngine
        print(f"\n{BOLD}=== Running LLM-as-a-Judge Evaluation (Bias Controlled) ==={RESET}")
        if args.judge_model:
            from evaluation.judge import OpenAICompatibleJudge
            judge = OpenAICompatibleJudge(args.judge_model, args.judge_base_url or cfg.base_url,
                                          args.judge_api_key or cfg.api_key)
            engine = EvaluationEngine(judge, judge_model_name=args.judge_model)
        else:
            print(f"{RED}No --judge-model given: using the offline mock judge. Its scores come from fixed keyword "
                  f"rules, not an LLM, so don't report them.{RESET}")
            engine = EvaluationEngine()
        comp_report = asyncio.run(engine.evaluate_with_judge(
            runs=runs,
            messages=messages,
            system_name=args.system,
            model_name=cfg.model,
            sample_size=min(5, len(runs)),
        ))
        scorecard.comprehensive_report = comp_report

    report_md = format_scorecard_markdown(scorecard)
    if scorecard.comprehensive_report and getattr(scorecard.comprehensive_report, "judge_scores", None):
        comp_md = scorecard.comprehensive_report.format_markdown()
        for sec in comp_md.split("\n## "):
            if "LLM-as-a-Judge" in sec:
                report_md += "\n\n---\n\n## 6. " + sec[sec.find("LLM-as-a-Judge"):]
                break
    print("\n" + report_md + "\n")

    # Save outputs if requested
    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(scorecard.to_dict(), indent=2), encoding="utf-8")
        print(f"Scorecard JSON saved to: {out_p}")

    if args.markdown_output:
        md_p = Path(args.markdown_output)
        md_p.parent.mkdir(parents=True, exist_ok=True)
        md_p.write_text(report_md, encoding="utf-8")
        print(f"Scorecard Markdown saved to: {md_p}")


if __name__ == "__main__":
    main()

