"""Try the tools on one message without the agent.

  python demo.py                                   # the DBS example, from the test snapshot
  python demo.py "message text" --sender "+65 8123 4567" --claims DBS --live
  python demo.py --email path/to/message.eml
"""
import argparse
import json
import os
from pathlib import Path

DBS_SMS = ("DBS: Your account is locked. Verify within 24h at bit.ly/dbs-sg-verify "
           "or call +65 8123 4567")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("text", nargs="?", default=DBS_SMS)
    p.add_argument("--sender", default="+65 8123 4567")
    p.add_argument("--claims", default="DBS", help="organisation the message claims to be from")
    p.add_argument("--email", help="path to a raw .eml file to check")
    p.add_argument("--live", action="store_true", help="query the internet instead of the snapshot")
    args = p.parse_args()

    if not args.live:
        os.environ.setdefault("SCAMLENS_LOOKUP_MODE", "replay")
        os.environ.setdefault("SCAMLENS_SNAPSHOT", str(Path(__file__).parent / "tests/fixtures/snapshot.json"))

    from scamlens_tools.email_checker import check_email
    from scamlens_tools.link_checker import check_links
    from scamlens_tools.sender_checker import check_sender

    if args.email:
        print(json.dumps(check_email(Path(args.email).read_text(encoding="utf-8")), indent=2))
        return
    print("== check_link ==")
    print(json.dumps(check_links(args.text), indent=2))
    print("\n== check_sender ==")
    print(json.dumps(check_sender(args.sender, args.claims), indent=2))


if __name__ == "__main__":
    main()
