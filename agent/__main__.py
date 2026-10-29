"""Command line: python -m agent "DBS: Your account is locked. Verify at dbs-secure.co" --sender DBS"""
import argparse

from .config import preset
from .run import run_scamlens
from .tracing import load_trace


def main():
    ap = argparse.ArgumentParser(description="Investigate one message with ScamLens.")
    ap.add_argument("text")
    ap.add_argument("--channel", default="sms", choices=["sms", "email", "chat"])
    ap.add_argument("--sender")
    ap.add_argument("--headers", help="raw email headers")
    ap.add_argument("--system", default="S4", choices=["S3", "S4"])
    args = ap.parse_args()

    message = {"text": args.text, "channel": args.channel, "sender": args.sender, "headers": args.headers}
    result = run_scamlens(message, preset(args.system))

    for ev in load_trace(result.trace_path):
        d = ev["data"]
        if ev["type"] == "llm_call" and d.get("role") == "investigator" and d.get("thought"):
            print(f"🧠 {d['thought'].strip()}")
        elif ev["type"] == "tool_call":
            print(f"🔧 [{d['id'] or '-'}] {d['name']}({d['args']}) -> {d['result']}")
        elif ev["type"] == "review":
            print(f"🧐 reviewer: {'approved' if d['approved'] else d['issues']}")

    v = result.verdict
    print(f"\n=== {v.risk.upper()} ===")
    for f in v.findings:
        print(f"  • {f.claim}  {f.evidence}")
    if v.could_not_check:
        print("Could not check:", *v.could_not_check, sep="\n  - ")
    print("Next steps:", *v.next_steps, sep="\n  - ")
    print(f"\n{result.tool_calls} tool calls, {result.prompt_tokens + result.completion_tokens} tokens, "
          f"{result.latency_s}s. Trace: {result.trace_path}")


if __name__ == "__main__":
    main()
