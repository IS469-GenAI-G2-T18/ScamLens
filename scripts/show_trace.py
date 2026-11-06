"""Replay a saved trace in the terminal.

    python scripts/show_trace.py traces/smoke/S4-smoke/s01-S4-smoke.jsonl
    python scripts/show_trace.py traces/smoke/S4-smoke/s01-S4-smoke.jsonl --full
    python scripts/show_trace.py --latest                # the most recent trace
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.console import print_event
from agent.tracing import load_trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--full", action="store_true", help="don't shorten long values")
    args = ap.parse_args()

    if args.latest:
        traces = sorted((ROOT / "traces").rglob("*.jsonl"), key=lambda p: p.stat().st_mtime)
        if not traces:
            sys.exit("No traces yet. Run something first.")
        path = traces[-1]
    elif args.path:
        path = Path(args.path)
    else:
        ap.error("give a trace path, or --latest")

    print(f"Trace: {path}")
    for event in load_trace(str(path)):
        print_event(event, full=args.full)


if __name__ == "__main__":
    main()
