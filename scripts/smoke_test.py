"""Run the agent over a small labelled file and print one line per message.
Not the real evaluation (that's Member 4's runner); just a quick "is it working?" check.

    python scripts/smoke_test.py                       # S4 on data/sample_messages.jsonl
    python scripts/smoke_test.py --system S3 --file data/sample_messages.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent import preset, run_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / "data" / "sample_messages.jsonl"))
    ap.add_argument("--system", default="S4", choices=["S3", "S4"])
    ap.add_argument("--tag", default="smoke")
    args = ap.parse_args()

    messages = [json.loads(line) for line in open(args.file, encoding="utf-8") if line.strip()]
    results = run_batch(messages, preset(args.system), tag=f"{args.system}-{args.tag}")

    correct = 0
    print(f"{'id':<5} {'label':<8} {'verdict':<15} {'tools':<45} {'tok':>6} {'sec':>5}  review")
    for m, r in zip(messages, results):
        predicted_scam = r.verdict.risk == "likely_scam"
        ok = predicted_scam == (m.get("label") == "scam")
        correct += ok
        review = {None: "-", True: "ok", False: "FAILED"}[r.review_approved] + (f" (sent back {r.review_rounds}x)" if r.review_rounds else "")
        print(f"{m['id']:<5} {m.get('label', '?'):<8} {r.verdict.risk:<15} {','.join(r.tools_used)[:45]:<45} "
              f"{r.prompt_tokens + r.completion_tokens:>6} {r.latency_s:>5.1f}  {review}{'' if ok else '  ✗'}"
              f"{'  ERROR ' + r.error if r.error else ''}")
    print(f"\n{correct}/{len(messages)} correct (unsure counts as 'not scam'). Traces in traces/")


if __name__ == "__main__":
    main()
