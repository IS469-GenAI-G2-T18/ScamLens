"""Delete old traces from single investigations (traces/investigate/) and smoke tests (traces/smoke/).

Comparison traces (traces/compare/) are never deleted: the Compare page opens them from saved results.

    python scripts/prune_traces.py --dry-run     # list what would be deleted
    python scripts/prune_traces.py               # delete traces older than 14 days
    python scripts/prune_traces.py --days 3
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.config import AgentConfig
from agent.tracing import prune_traces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=float, default=14, help="delete traces older than this (default 14)")
    ap.add_argument("--dry-run", action="store_true", help="only list what would be deleted")
    args = ap.parse_args()

    trace_dir = AgentConfig().trace_dir
    old = prune_traces(trace_dir, args.days, dry_run=args.dry_run)
    for path in old:
        print(path.relative_to(trace_dir))
    verb = "Would delete" if args.dry_run else "Deleted"
    print(f"{verb} {len(old)} trace{'s' if len(old) != 1 else ''} older than {args.days:g} days from {trace_dir}")


if __name__ == "__main__":
    main()
