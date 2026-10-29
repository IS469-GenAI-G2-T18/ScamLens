"""The real server must match CONTRACTS.md section 2: same tool names and arguments,
and at least every field the mock server returns, so the agent works unchanged."""
import asyncio
import json
import sys
from pathlib import Path

import pytest

from scamlens_tools import lookups

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures" / "snapshot.json"
HAS_MOCK = (ROOT / "mock_tools" / "server.py").exists()


@pytest.fixture(autouse=True)
def replay(monkeypatch):
    monkeypatch.setenv("SCAMLENS_LOOKUP_MODE", "replay")
    monkeypatch.setenv("SCAMLENS_SNAPSHOT", str(FIXTURE))
    for key in ("GOOGLE_SAFE_BROWSING_KEY", "URLHAUS_AUTH_KEY", "SCAMLENS_BLOCKLISTS"):
        monkeypatch.delenv(key, raising=False)
    lookups.reset_cache()
    yield
    lookups.reset_cache()


def call(server_module, name, args):
    res = asyncio.run(server_module.mcp.call_tool(name, args))
    blocks = res[0] if isinstance(res, tuple) else getattr(res, "content", res)  # mcp 1.x / 2.x
    return json.loads("".join(getattr(b, "text", "") for b in blocks))


@pytest.fixture(scope="module")
def real():
    import server
    return server


@pytest.fixture(scope="module")
def mock():
    if not HAS_MOCK:
        pytest.skip("mock_tools/server.py not in this checkout")
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    import mock_tools.server as m
    return m


EMAIL_HEADERS = """Authentication-Results: mx.google.com; spf=fail smtp.mailfrom=dbs-alerts.top; dkim=none; dmarc=fail
From: "DBS Bank Security" <security@dbs-alerts.top>
Reply-To: help.dbs.sg@gmail.com
Return-Path: <bounce@mailer.xyz>
Subject: Your DBS account is suspended"""

CASES = [
    ("check_link", {"url": "bit.ly/dbs-sg-verify"}),
    ("check_link", {"url": "https://www.dbs.com.sg/personal"}),
    ("check_link", {"url": "https://paypa1.com/login"}),
    ("check_sender", {"sender": "DBS", "channel": "sms"}),
    ("check_sender", {"sender": "+65 8123 4567", "channel": "sms"}),
    ("check_sender", {"sender": "1800 111 1111", "channel": "sms"}),
    ("check_sender", {"sender": "DBS Bank <alerts@dbs-alerts.top>", "channel": "email"}),
    ("check_sender", {"sender": "Mum", "channel": "chat"}),
    ("check_email_headers", {"headers": EMAIL_HEADERS}),
    ("quick_score", {"text": "DBS: Your account is locked. Verify at dbs-secure.co within 24h."}),
]


def test_tool_names_cover_the_contract(real):
    names = {t.name for t in asyncio.run(real.mcp.list_tools())}
    assert {"check_link", "check_sender", "check_email_headers", "quick_score"} <= names
    if HAS_MOCK:
        assert {"search_advisories"} <= names


@pytest.mark.parametrize("name,args", CASES, ids=[f"{n}-{i}" for i, (n, _) in enumerate(CASES)])
def test_real_tools_return_every_mock_field(real, mock, name, args):
    got = call(real, name, args)
    expected = set(getattr(mock, name)(**args)) - {"source", "notes", "number", "sender_id", "name"}
    assert got["ok"] is True
    assert expected <= set(got), f"missing contract fields: {expected - set(got)}"


def test_scam_link_values(real):
    r = call(real, "check_link", {"url": "bit.ly/dbs-sg-verify"})
    assert r["is_shortener"] is True
    assert r["lookalike_of"] == "dbs.com.sg"
    assert r["age_days"] == 3 and r["is_official"] is False


def test_email_sender_mismatch(real):
    r = call(real, "check_sender", {"sender": "DBS Bank <alerts@dbs-alerts.top>", "channel": "email"})
    assert r["claimed_org"] == "DBS" and r["display_name_mismatch"] is True


def test_headers_values(real):
    r = call(real, "check_email_headers", {"headers": EMAIL_HEADERS})
    assert r["reply_to_mismatch"] is True
    assert (r["spf"], r["dkim"], r["dmarc"]) == ("fail", "none", "fail")
    assert r["return_path_domain"] == "mailer.xyz"


def test_errors_come_back_as_ok_false(real):
    assert call(real, "check_link", {"url": ""})["ok"] is False
    assert call(real, "check_email_headers", {"headers": ""})["ok"] is False
    assert call(real, "quick_score", {"text": "   "})["ok"] is False
