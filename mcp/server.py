"""ScamLens MCP tool server (the real tools, replacing mock_tools/server.py).

Tool names, arguments and fields follow CONTRACTS.md section 2, so the agent works unchanged.
Point the agent at it with this line in .env:   MCP_SERVER_CMD=python mcp/server.py

Run alone to check it starts:  python mcp/server.py   (it waits for MCP messages on stdin)
The docstrings are what the LLM reads to choose a tool, so keep them clear.

quick_score belongs to Member 3. Until its real version lands here, the mock version is served
so the agent keeps every contract tool (its results say "source": "mock").
"""
import sys
from pathlib import Path

try:  # mcp 1.x (the version the team pins)
    from mcp.server.fastmcp import FastMCP as MCPServer
except ImportError:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer

from scamlens_tools import contract
from scamlens_tools.advisories import search_advisories as _search_advisories
from scamlens_tools.advisories import warm_up as _warm_up_advisories
from scamlens_tools.conversation import check_conversation as _check_conversation
from scamlens_tools.qr_checker import check_qr as _check_qr

ROOT = Path(__file__).resolve().parents[1]

# The agent starts this server with a minimal environment, so settings such as
# SCAMLENS_LOOKUP_MODE, SCAMLENS_SNAPSHOT and the blocklist keys are read from the project's .env.
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

try:
    mcp = MCPServer("scamlens-tools", log_level="WARNING")
except TypeError:  # mcp 2.x has no log_level argument
    mcp = MCPServer("scamlens-tools")


def _safe(name, fn, *args) -> dict:
    """Tools must never crash the server (CONTRACTS.md): errors come back as {"ok": False}."""
    try:
        return fn(*args)
    except Exception as e:
        return {"ok": False, "error": f"{name} failed: {type(e).__name__}: {e}"}


@mcp.tool()
def check_link(url: str) -> dict:
    """Check one link without opening it. Pass the link exactly as it appears in the message.

    Follows short links (bit.ly etc.) to where they really go, then reports for that destination:
    whether it is an official website and whose, whether it imitates a known brand (look-alike
    spelling, look-alike letters, punycode, brand name in an unofficial domain), and how many days
    ago the domain was registered. Also reports known-bad link lists, whether the site handles
    email, and when it got its first security certificate. Call once per link.
    """
    return _safe("check_link", contract.link, url)


@mcp.tool()
def check_sender(sender: str, channel: str = "sms", claimed_org: str = "") -> dict:
    """Check whether a sender really belongs to the organisation it claims to be.

    sender: an SMS sender ID (e.g. "DBS"), a phone number, or an email sender such as
    "DBS Bank <alerts@dbs-alerts.top>". channel: "sms", "email" or "chat".
    claimed_org (optional): who the message says it is from, e.g. "DBS", to compare against
    that organisation's real contacts. Reports whether it is official, the number's country
    and type (mobile, hotline), overseas numbers, and email display names that don't match the address.
    """
    return _safe("check_sender", contract.sender, sender, channel, claimed_org)


@mcp.tool()
def check_email_headers(headers: str) -> dict:
    """Check raw email headers. Use only for emails.

    Reports SPF, DKIM and DMARC results, the From, Reply-To and Return-Path domains, and whether
    replies would go to a different domain than the sender's.
    """
    return _safe("check_email_headers", contract.email_headers, headers)


@mcp.tool()
def check_qr(image: str) -> dict:
    """Read QR codes in an image (a file path or base64 image) and check what they point to.

    Use when the user provides a screenshot, poster or letter with a QR code. Links inside are
    checked like check_link. Singapore payment codes (SGQR/PayNow) are unpacked to show the
    merchant name and the PayNow number or UEN the money would go to.
    """
    def run(img):
        return {"ok": True, **_check_qr(img)}
    return _safe("check_qr", run, image)


@mcp.tool()
def check_conversation(text: str) -> dict:
    """Check a whole chat or message thread (several messages, one per line) for how it builds up to a scam.

    Use for WhatsApp, Telegram or SMS conversations with more than one message, especially job,
    investment, romance or "police officer" chats. Lists each warning sign (offer of easy money, move to
    another app, request for money, codes or app installs, pressure, secrecy) with the line where it first
    appears and a quote, and names the scam pattern it matches. It reads wording only; finding nothing
    is not proof the chat is safe.
    """
    def run(t):
        if not t.strip():
            return {"ok": False, "error": "No conversation text given"}
        return {"ok": True, **_check_conversation(t)}
    return _safe("check_conversation", run, text)


@mcp.tool()
def search_advisories(query: str, k: int = 3) -> dict:
    """Search official Singapore scam advisories (Singapore Police Force and others) for scams like this one.

    query: describe the scam in a few words ("parcel redelivery fee link", "part-time job liking videos
    deposit"), or paste the key sentence of the message. Each result has a relevance score from 0 to 1,
    the official advice (use it for next_steps) and a source link. `match` says how close the best result is:
    "strong" = the message follows a known scam pattern (one warning sign, not proof: genuine bank and
    delivery messages are about the same topics), "weak" = try again with more specific words,
    "none" = no advisory covers it (that does not mean safe). If the result has a `warning` that the
    message looks like a genuine one, rely on the link and sender checks instead.
    """
    return _safe("search_advisories", _search_advisories, query, k)


# quick_score belongs to Member 3: served from the mock until the real one is added here.
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # appended, so the installed `mcp` package still wins over this folder
try:
    from mock_tools.server import quick_score as _mock_quick_score
except ImportError:
    _mock_quick_score = None

if _mock_quick_score:
    @mcp.tool()
    def quick_score(text: str) -> dict:
        """Fast first opinion from a small trained classifier: probability (0 to 1) that the text is a scam.
        It only reads wording; it cannot check links or senders."""
        return _safe("quick_score", _mock_quick_score, text)


if __name__ == "__main__":
    # Load the advisory search model in the background, so the first search isn't slowed by it.
    import threading
    threading.Thread(target=_warm_up_advisories, daemon=True).start()
    mcp.run()
