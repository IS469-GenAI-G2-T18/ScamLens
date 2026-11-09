"""The checks that go beyond list lookups: official contacts to suggest, gaps the tools could
not check, and scam patterns that only show across a whole conversation."""
import asyncio
import json
from pathlib import Path

import pytest

from scamlens_tools import lookups
from scamlens_tools.conversation import check_conversation

FIXTURE = Path(__file__).parent / "fixtures" / "snapshot.json"

JOB_CHAT = """Hi, I'm Amanda from Shopee HR team, we got your number from JobStreet
Part-time job, work from home, earn $300 daily, no experience needed
Just like videos on YouTube and send us screenshots
Please add our coordinator on Telegram t.me/amanda_task
To unlock your earnings you need to top-up $500 first
Do it within 30 minutes or your slot expires"""

POLICE_CHAT = """This is Inspector Tan from SPF. Your bank account is linked to a money laundering case.
You must keep this confidential and don't tell your family.
Transfer your savings to the safe account for investigation."""

FAMILY_CHAT = """Hi dear, dinner at 7?
Ok mom, can you buy milk
Sure, the wifi password is on the fridge"""


@pytest.fixture(autouse=True)
def replay(monkeypatch):
    monkeypatch.setenv("SCAMLENS_LOOKUP_MODE", "replay")
    monkeypatch.setenv("SCAMLENS_SNAPSHOT", str(FIXTURE))
    for key in ("GOOGLE_SAFE_BROWSING_KEY", "URLHAUS_AUTH_KEY", "SCAMLENS_BLOCKLISTS"):
        monkeypatch.delenv(key, raising=False)
    lookups.reset_cache()
    yield
    lookups.reset_cache()


def call(name, args):
    import server
    res = asyncio.run(server.mcp.call_tool(name, args))
    blocks = res[0] if isinstance(res, tuple) else getattr(res, "content", res)  # mcp 1.x / 2.x
    return json.loads("".join(getattr(b, "text", "") for b in blocks))


# ---- official contacts and gaps --------------------------------------------------

def test_lookalike_link_gives_the_real_contacts():
    r = call("check_link", {"url": "bit.ly/dbs-sg-verify"})
    assert r["official_contact"]["org"] == "DBS"
    assert r["official_contact"]["websites"][0] == "dbs.com.sg"
    assert r["official_contact"]["phones"]


def test_link_reports_what_it_could_not_check():
    r = call("check_link", {"url": "https://example-unlisted-site.com"})
    assert "when the domain was registered" in r["could_not_check"]
    assert any("known-bad link lists" in g for g in r["could_not_check"])  # no API keys in tests


def test_sender_claiming_a_bank_gives_the_real_contacts():
    r = call("check_sender", {"sender": "+65 8123 4567", "channel": "sms", "claimed_org": "DBS"})
    assert r["official_contact"]["org"] == "DBS"
    r = call("check_sender", {"sender": "DBS Bank <alerts@dbs-alerts.top>", "channel": "email"})
    assert r["official_contact"]["websites"][0] == "dbs.com.sg"


def test_unknown_number_with_no_claim_says_so():
    r = call("check_sender", {"sender": "+65 8123 4567", "channel": "sms"})
    assert r["could_not_check"]


# ---- conversation checker --------------------------------------------------------

def test_job_scam_chat_is_traced_step_by_step():
    r = check_conversation(JOB_CHAT)
    assert [p["pattern"] for p in r["matched_patterns"]] == ["job_scam"]
    assert r["escalates_to_a_request"] is True
    assert r["first_request"]["first_seen_line"] == 5
    assert r["risk"] == "high"
    order = [s["signal"] for s in r["signals"]]
    assert order.index("move_off_platform") < order.index("payment_request")


def test_police_impersonation_chat():
    r = check_conversation(POLICE_CHAT)
    assert "government_impersonation" in [p["pattern"] for p in r["matched_patterns"]]
    assert r["risk"] == "high"


def test_family_chat_is_not_flagged_but_not_called_safe():
    r = check_conversation(FAMILY_CHAT)
    assert r["matched_patterns"] == [] and r["first_request"] is None
    assert r["risk"] == "unknown"


def test_notifications_are_not_payment_requests():
    for text in ["OCBC: You made a PayNow transfer of SGD 45.00 to TAN AH KOW on 06 Nov 19:42. Not you? Call 1800 363 3333.",
                 "Your salary deposit of $3,200 has been credited", "SGD 250.00 was transferred from your account"]:
        assert "payment_request" not in {s["signal"] for s in check_conversation(text)["signals"]}, text
    for text in ["Pls make a transfer of $8,500 to this supplier account today", "VIP level requires a $3,981 deposit.",
                 "Can PayNow $450 to this number?", "Transfer your savings to the safe account."]:
        assert "payment_request" in {s["signal"] for s in check_conversation(text)["signals"]}, text


def test_conversation_tool_through_the_server():
    r = call("check_conversation", {"text": JOB_CHAT})
    assert r["ok"] is True and r["risk"] == "high"
    assert call("check_conversation", {"text": "  "})["ok"] is False


def test_safety_lines_and_fraud_checks_are_not_requests():
    for text in ("UOB: Did you just try to transfer SGD 5,893 to a new payee? Reply Y or N. Never share your OTP.",
                 "FYI our company IT will never ask for your password.",
                 "DBS: Do not share your OTP with anyone, including bank staff."):
        r = check_conversation(text)
        asks = {s["signal"] for s in r["signals"]} & {"payment_request", "credentials_request"}
        assert not asks and r["risk"] == "unknown", (text, r["signals"])
    assert "Only one message" in check_conversation("Never share your OTP.")["note"]


def test_a_request_after_a_safety_line_still_counts():
    r = check_conversation("Do not tell anyone about this, send me the OTP now.")
    assert "credentials_request" in {s["signal"] for s in r["signals"]}
    r = check_conversation("Did you get my message?\nPlease send SGD 500 to this account today.")
    assert "payment_request" in {s["signal"] for s in r["signals"]} and "Only one" not in r["note"]
