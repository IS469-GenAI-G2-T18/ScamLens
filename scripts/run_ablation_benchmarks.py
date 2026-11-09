"""Ablation benchmark runner across S1, S2, S3, and S4 baselines.

Usage:
    python scripts/run_ablation_benchmarks.py
    python scripts/run_ablation_benchmarks.py --file data/sample_messages.jsonl --output results/ablation_table.md
    python scripts/run_ablation_benchmarks.py --systems S1,S3,S4 --json-output results/ablation.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.console import BOLD, RESET
from evaluation.ablation import run_ablation_suite


def main():
    parser = argparse.ArgumentParser(description="Run ScamLens Baselines Ablation Benchmark")
    parser.add_argument("--file", default=str(ROOT / "data" / "sample_messages.jsonl"), help="Path to evaluation dataset")
    parser.add_argument("--systems", default="S1,S2,S3,S4", help="Comma-separated systems to evaluate")
    parser.add_argument("--only", default=None, help="Filter to specific comma-separated message IDs")
    parser.add_argument("--output", default=None, help="Path to write Markdown summary table")
    parser.add_argument("--json-output", default=None, help="Path to write JSON benchmark report")
    args = parser.parse_args()

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]

    with open(args.file, encoding="utf-8") as f:
        messages = [json.loads(line) for line in f if line.strip()]

    if args.only:
        wanted = set(t.strip() for t in args.only.split(",") if t.strip())
        messages = [m for m in messages if m.get("id") in wanted]

    print(f"\n{BOLD}=== Running ScamLens Baseline Ablation Suite ==={RESET}")
    print(f"Dataset : {args.file} ({len(messages)} items)")
    print(f"Baselines: {', '.join(systems)}\n")

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    report = run_ablation_suite(messages, systems=systems, trace_prefix=f"ablation-{timestamp}")

    table_md = report.format_markdown_table()
    print("\n" + table_md + "\n")

    if args.output:
        p = Path(args.output)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(table_md, encoding="utf-8")
        print(f"Markdown table saved to: {p}")

    if args.json_output:
        jp = Path(args.json_output)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"JSON benchmark report saved to: {jp}")


if __name__ == "__main__":
    main()

