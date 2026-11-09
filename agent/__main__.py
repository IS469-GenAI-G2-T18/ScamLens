"""Investigate one message and watch every step live.

    python -m agent "DBS: Your account is locked. Verify at dbs-secure.co" --sender DBS
    python -m agent --sample s03            # a message from data/sample_messages.jsonl
    python -m agent --sample s03 --system S3 --full
"""
import argparse
import json

from .config import ROOT, preset
from .console import print_event
from .run import run_scamlens

SAMPLES = ROOT / "data" / "sample_messages.jsonl"


def main():
    ap = argparse.ArgumentParser(description="Investigate one message with ScamLens.")
    ap.add_argument("text", nargs="?")
    ap.add_argument("--sample", help=f"id of a message in {SAMPLES.relative_to(ROOT)}")
    ap.add_argument("--channel", default="sms", choices=["sms", "email", "chat"])
    ap.add_argument("--sender")
    ap.add_argument("--headers", help="raw email headers")
    ap.add_argument("--system", default="S4", choices=["S1", "S2", "S3", "S4"])
    ap.add_argument("--full", action="store_true", help="don't shorten tool results and thoughts")
    args = ap.parse_args()

    if args.sample:
        samples = {m["id"]: m for m in map(json.loads, SAMPLES.read_text(encoding="utf-8").splitlines()) if m}
        if args.sample not in samples:
            ap.error(f"no sample {args.sample!r}; choose from {', '.join(samples)}")
        message = samples[args.sample]
    elif args.text:
        message = {"text": args.text, "channel": args.channel, "sender": args.sender, "headers": args.headers}
    else:
        ap.error("give the message text, or --sample <id>")

    print(f"Message: {message['text']!r}  (channel={message.get('channel')}, sender={message.get('sender')})")
    result = run_scamlens(message, preset(args.system), on_event=lambda e: print_event(e, full=args.full))
    print(f"\nTrace saved: {result.trace_path}")


if __name__ == "__main__":
    main()
