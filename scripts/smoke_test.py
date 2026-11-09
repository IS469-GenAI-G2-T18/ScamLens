"""Run the agent over a small labelled file, printing progress as each message finishes.
Not the real evaluation (that's Member 4's runner); just a quick "is it working?" check.

    python scripts/smoke_test.py                       # S4 on data/sample_messages.jsonl
    python scripts/smoke_test.py -v                    # also show every step live
    python scripts/smoke_test.py --system S3 --only s01,g01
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "data" / "sample_messages.jsonl"))
    ap.add_argument("--system", default="S4", choices=["S1", "S2", "S3", "S4"])
    ap.add_argument("--tag", default=None, help="run-id tag; default smoke-<HHMMSS> so runs never share a trace file")
    ap.add_argument("--only", help="comma-separated message ids")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every agent step live")
    args = ap.parse_args()

    args.tag = args.tag or time.strftime("smoke-%H%M%S")
    messages = [json.loads(line) for line in open(args.file, encoding="utf-8") if line.strip()]
    if args.only:
        wanted = set(args.only.split(","))
        messages = [m for m in messages if m["id"] in wanted]
    total = len(messages)
    group = f"smoke/{args.system}-{args.tag}"
    print(f"Running {args.system} on {total} messages. Traces → traces/{group}/   (Ctrl+C to stop)\n")
    print(f"{'':7} {'id':<5} {'label':<8} {'verdict':<15} {'tools':<42} {'tok':>6} {'sec':>6}  review")

    score = {"correct": 0}

    def on_result(i, m, r):
        ok = (r.verdict.risk == "likely_scam") == (m.get("label") == "scam")
        score["correct"] += ok
        review = {None: "-", True: "ok", False: "FAILED"}[r.review_approved]
        if r.review_rounds:
            review += f" (sent back {r.review_rounds}x)"
        mark = f"{GREEN}✓{RESET}" if ok else f"{RED}✗{RESET}"
        print(f"{mark} [{i + 1}/{total}] {m['id']:<5} {m.get('label', '?'):<8} {r.verdict.risk:<15} "
              f"{','.join(r.tools_used)[:42]:<42} {r.prompt_tokens + r.completion_tokens:>6} {r.latency_s:>6.1f}  "
              f"{review}{RED + '  ERROR ' + r.error + RESET if r.error else ''}", flush=True)
        if args.verbose:
            print(f"{DIM}{'─' * 100}{RESET}")

    run_batch(messages, preset(args.system, trace_group=group), tag=f"{args.system}-{args.tag}",
              on_event=print_event if args.verbose else None, on_result=on_result)
    print(f"\n{BOLD}{score['correct']}/{total} correct{RESET} (unsure counts as 'not scam'). "
          f"Replay one with: python scripts/show_trace.py traces/{group}/<id>-{args.system}-{args.tag}.jsonl")


if __name__ == "__main__":
    main()
