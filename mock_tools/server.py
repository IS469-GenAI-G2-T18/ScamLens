"""MOCK MCP tool server, so the agent can be built before Member 2's and Member 3's real tools exist.

Same tool names, inputs and output shapes as CONTRACTS.md. The logic is deliberately simple
and the data is a tiny hand-made sample. Every result says "source": "mock".
Replace it by setting MCP_SERVER_CMD in .env to the real server.

Run alone to check it starts:  python mock_tools/server.py   (it waits for MCP messages on stdin)
"""
import hashlib
import re
import unicodedata
from urllib.parse import urlparse

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("scamlens-mock-tools", log_level="WARNING")

OFFICIAL_DOMAINS = {
    "dbs.com.sg": "DBS Bank", "dbs.com": "DBS Bank", "posb.com.sg": "POSB", "ocbc.com": "OCBC Bank",
    "uob.com.sg": "UOB", "singpass.gov.sg": "Singpass", "gov.sg": "Singapore Government",
    "police.gov.sg": "Singapore Police Force", "iras.gov.sg": "IRAS", "cpf.gov.sg": "CPF Board",
    "singpost.com": "SingPost", "smu.edu.sg": "SMU", "scamshield.gov.sg": "ScamShield",
}
BRANDS = {
    "dbs": "dbs.com.sg", "posb": "posb.com.sg", "ocbc": "ocbc.com", "uob": "uob.com.sg",
    "singpass": "singpass.gov.sg", "iras": "iras.gov.sg", "cpf": "cpf.gov.sg",
    "singpost": "singpost.com", "smu": "smu.edu.sg",
}
OFFICIAL_SMS_IDS = {"DBS": "DBS Bank", "POSB": "POSB", "OCBC": "OCBC Bank", "UOB": "UOB",
                    "SingPost": "SingPost", "gov.sg": "Singapore Government", "SMU": "SMU", "Singpass": "Singpass"}
OFFICIAL_PHONES = {"18001111111": "DBS Bank", "18003633333": "OCBC Bank", "18002222121": "UOB",
                   "18002550000": "Singapore Police Force", "1799": "ScamShield helpline"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "rb.gy", "cutt.ly", "shorturl.at", "tiny.cc"}
CONFUSABLES = {"а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ѕ": "s",
               "ԁ": "d", "ο": "o", "α": "a", "0": "o", "1": "l"}

ADVISORIES = [
    {"title": "Phishing SMS impersonating banks",
     "snippet": "Scammers send SMS claiming the victim's bank account is locked or suspended, with a link to a fake "
                "login page that steals credentials and OTPs. Banks will not send clickable links by SMS.",
     "source": "mock advisory (replace with SPF/ScamShield text)"},
    {"title": "Fake parcel delivery notices",
     "snippet": "Messages claim a parcel is held and ask for a small redelivery or customs fee through a link. "
                "The payment page steals card details.",
     "source": "mock advisory"},
    {"title": "Job scams offering easy online tasks",
     "snippet": "Victims are offered high pay for simple tasks such as liking videos, then asked to pay deposits "
                "to unlock earnings. Usually starts on WhatsApp or Telegram.",
     "source": "mock advisory"},
    {"title": "Government official impersonation",
     "snippet": "Callers or messages pretend to be from the police, MOM, ICA or MAS, claim the victim is under "
                "investigation, and demand money transfers or banking details.",
     "source": "mock advisory"},
    {"title": "Investment scams",
     "snippet": "Promises of guaranteed high returns on crypto or forex platforms, often promoted by fake "
                "celebrities or new online friends.",
     "source": "mock advisory"},
    {"title": "Requests to share OTP or Singpass details",
     "snippet": "No legitimate organisation will ask for your OTP, Singpass password or 2FA approval by message or call.",
     "source": "mock advisory"},
]


def _skeleton(s: str) -> str:
    s = unicodedata.normalize("NFKC", s.lower())
    return "".join(CONFUSABLES.get(ch, ch) for ch in s)


def _registered_domain(host: str) -> str:
    parts = host.split(".")
    if len(parts) >= 3 and parts[-2] in {"com", "edu", "gov", "org", "net"} and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _official_owner(host: str) -> str | None:
    for domain, owner in OFFICIAL_DOMAINS.items():
        if host == domain or host.endswith("." + domain):
            return owner
    return None


def _edit_distance_1(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    short, long_ = sorted((a, b), key=len)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def _fake_age(host: str, young: bool) -> int:
    h = int(hashlib.sha256(host.encode()).hexdigest(), 16)
    return 1 + h % 14 if young else 200 + h % 4000


@mcp.tool()
def check_link(url: str) -> dict:
    """Check a link: is it an official website, a look-alike of a known Singapore brand,
    a link shortener, and how old is its domain? Pass the link exactly as it appears."""
    if not re.match(r"^\w+://", url):
        url = "http://" + url
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    if not host:
        return {"ok": False, "error": f"Could not read a domain from {url!r}"}

    owner = _official_owner(host)
    skel = _skeleton(host)
    non_ascii = any(ord(c) > 127 for c in host)
    lookalike_of, reason = None, None
    if not owner:
        reg_label = _skeleton(_registered_domain(host).split(".")[0])
        for brand, real in BRANDS.items():
            if brand in skel.replace("-", ".").split(".") or brand in reg_label:
                lookalike_of, reason = real, f'uses the brand name "{brand}" but is not {real}'
            elif _edit_distance_1(reg_label, brand):
                lookalike_of, reason = real, f'"{reg_label}" is one letter away from "{brand}"'
            if lookalike_of:
                break
        if non_ascii and not lookalike_of:
            lookalike_of, reason = None, "contains non-ASCII look-alike letters"

    return {
        "ok": True, "source": "mock",
        "domain": host,
        "registered_domain": _registered_domain(host),
        "is_official": owner is not None,
        "official_owner": owner,
        "lookalike_of": lookalike_of,
        "lookalike_reason": reason,
        "contains_non_ascii": non_ascii,
        "is_shortener": host in SHORTENERS,
        "age_days": 9000 if owner else _fake_age(host, young=bool(lookalike_of or non_ascii)),
    }


@mcp.tool()
def check_sender(sender: str, channel: str = "sms") -> dict:
    """Check whether a sender (SMS sender ID, phone number, or email address with display name)
    really belongs to the organisation it claims to be. channel is "sms", "email" or "chat"."""
    sender = sender.strip()
    if channel == "email" or "@" in sender:
        m = re.match(r'^\s*"?([^"<]*?)"?\s*<([^>]+)>\s*$', sender)
        display, address = (m.group(1).strip(), m.group(2).strip()) if m else ("", sender)
        domain = address.split("@")[-1].lower()
        owner = _official_owner(domain)
        claimed = next((OFFICIAL_DOMAINS[d] for b, d in BRANDS.items() if b in display.lower()), None)
        return {
            "ok": True, "source": "mock", "type": "email",
            "display_name": display, "address": address, "domain": domain,
            "is_official": owner is not None, "official_owner": owner,
            "claimed_org": claimed,
            "display_name_mismatch": bool(claimed and owner != claimed),
        }

    digits = re.sub(r"\D", "", sender)
    if digits:
        local = digits.removeprefix("65") if digits.startswith("65") and len(digits) == 10 else digits
        owner = OFFICIAL_PHONES.get(local)
        return {
            "ok": True, "source": "mock", "type": "phone", "number": sender,
            "is_official": owner is not None, "official_owner": owner,
            "is_overseas": sender.startswith("+") and not digits.startswith("65"),
            "notes": "Official hotline" if owner else "Not on the official contact list",
        }

    if channel == "chat":
        return {
            "ok": True, "source": "mock", "type": "contact_name", "name": sender,
            "is_registered": None, "official_owner": None,
            "notes": "A chat contact name is chosen by the user or sender and cannot be verified. "
                     "This is neither a warning sign nor proof of safety.",
        }

    owner = OFFICIAL_SMS_IDS.get(sender)
    return {
        "ok": True, "source": "mock", "type": "sms_sender_id", "sender_id": sender,
        "is_registered": owner is not None, "official_owner": owner,
        "notes": ("Registered SMS Sender ID. Note: scammers sometimes still send links that look official."
                  if owner else "Not a registered SMS Sender ID. In Singapore these are labelled 'Likely-SCAM'."),
    }


@mcp.tool()
def check_email_headers(headers: str) -> dict:
    """Check raw email headers: SPF/DKIM results, and whether From, Reply-To and Return-Path domains match."""
    def field(name):
        m = re.search(rf"^{name}:\s*(.+)$", headers, re.I | re.M)
        return m.group(1).strip() if m else None

    def domain_of(value):
        m = re.search(r"@([\w.-]+)", value or "")
        return m.group(1).lower() if m else None

    from_d, reply_d, return_d = domain_of(field("From")), domain_of(field("Reply-To")), domain_of(field("Return-Path"))
    auth = (field("Authentication-Results") or "").lower()
    get = lambda k: (re.search(rf"{k}=(\w+)", auth) or [None, "none"])[1]
    return {
        "ok": True, "source": "mock",
        "from_domain": from_d, "reply_to_domain": reply_d, "return_path_domain": return_d,
        "from_is_official": bool(from_d and _official_owner(from_d)),
        "reply_to_mismatch": bool(reply_d and from_d and reply_d != from_d),
        "spf": get("spf"), "dkim": get("dkim"), "dmarc": get("dmarc"),
    }


@mcp.tool()
def search_advisories(query: str, k: int = 3) -> dict:
    """Search official Singapore scam advisories. Returns the best matches with a relevance score from 0 to 1.
    If the best score is low, try again with more specific words (e.g. the scam type and organisation)."""
    q = set(re.findall(r"[a-z]{3,}", query.lower()))
    scored = []
    for adv in ADVISORIES:
        words = set(re.findall(r"[a-z]{3,}", (adv["title"] + " " + adv["snippet"]).lower()))
        score = len(q & words) / max(4, len(q))
        scored.append({**adv, "score": round(min(1.0, score * 1.5), 2)})
    scored.sort(key=lambda a: a["score"], reverse=True)
    return {"ok": True, "source": "mock", "query": query, "results": scored[:max(1, min(k, 5))]}


@mcp.tool()
def quick_score(text: str) -> dict:
    """Fast first opinion from a small trained classifier: probability (0 to 1) that the text is a scam.
    It only reads wording; it cannot check links or senders."""
    cues = ["verify", "locked", "suspended", "urgent", "24h", "click", "fee", "parcel", "prize", "won",
            "otp", "password", "investment", "guaranteed", "task", "commission", "police", "transfer"]
    hits = sum(c in text.lower() for c in cues)
    prob = round(1 / (1 + 2.718 ** (-(hits - 2))), 2)
    return {"ok": True, "source": "mock", "model": "mock-keyword-heuristic", "scam_prob": prob}


if __name__ == "__main__":
    mcp.run()
