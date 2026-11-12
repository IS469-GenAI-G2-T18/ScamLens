"""Email check: did this email really come from who it says, and where do replies go?

Works on the raw email (the .eml file, or "Show original" in Gmail). It reads the
receiving server's SPF/DKIM/DMARC verdicts from the Authentication-Results header
rather than re-checking signatures, which needs the original server context.
"""
from __future__ import annotations

import re
from email import policy
from email.parser import Parser
from email.utils import getaddresses, parseaddr

from .link_checker import lookalike_of, registered_domain
from .reference import find_brands_in_text, official_owner_of_domain

FREE_MAIL = {"gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "live.com", "yahoo.com",
             "yahoo.com.sg", "icloud.com", "proton.me", "protonmail.com", "aol.com", "gmx.com",
             "mail.com", "qq.com", "163.com"}
_AUTH_RE = re.compile(r"\b(spf|dkim|dmarc)\s*=\s*([a-z]+)", re.I)


def _domain(address: str) -> str:
    return registered_domain(address.rsplit("@", 1)[-1].lower()) if "@" in address else ""


def _auth_results(msg) -> dict[str, str]:
    results = {"spf": "missing", "dkim": "missing", "dmarc": "missing"}
    # The top-most header is added by the receiving server, the one we trust.
    headers = msg.get_all("Authentication-Results") or []
    if headers:
        for key, verdict in _AUTH_RE.findall(str(headers[0])):
            key = key.lower()
            if results[key] == "missing":
                results[key] = verdict.lower()
    return results


def check_email(raw_email: str) -> dict:
    msg = Parser(policy=policy.default).parsestr(raw_email, headersonly=True)
    from_name, from_addr = parseaddr(str(msg.get("From", "")))
    from_dom = _domain(from_addr)
    reply_to = [a for _, a in getaddresses([str(msg.get("Reply-To", ""))]) if a]
    return_path = parseaddr(str(msg.get("Return-Path", "")))[1]
    auth = _auth_results(msg)
    flags: list[str] = []
    high = False

    claimed = find_brands_in_text(f"{from_name} {msg.get('Subject', '')}")
    sender_brand = official_owner_of_domain(from_dom) if from_dom else None

    for brand in sorted(claimed):
        if sender_brand != brand:
            where = "a free email account" if from_dom in FREE_MAIL else from_dom or "an unknown address"
            flags.append(f"claims to be {brand} but was sent from {where}")
            high = True

    imitated, reasons = lookalike_of(from_dom) if from_dom and not sender_brand else (None, [])
    if imitated:
        flags.append(f"sender domain imitates {imitated}: " + "; ".join(reasons))
        high = True

    for addr in reply_to:
        if _domain(addr) != from_dom:
            flags.append(f"replies go to {addr}, not to the sender's domain")
            high = high or bool(claimed)
    if return_path and _domain(return_path) not in ("", from_dom):
        flags.append(f"bounce address is on a different domain ({_domain(return_path)})")

    for check in ("spf", "dkim", "dmarc"):
        if auth[check] in ("fail", "softfail", "permerror"):
            flags.append(f"{check.upper()} result is '{auth[check]}': the sending server isn't authorised for {from_dom}")
            high = high or check == "dmarc"
    if all(v == "missing" for v in auth.values()):
        flags.append("no authentication results in the headers (can't confirm the real sender)")

    if high:
        risk = "high"
    elif flags:
        risk = "medium"
    else:
        # DMARC pass only proves the email came from its From domain. Anyone can pass it for a domain they own, so it
        # means "safe" only for a domain we know belongs to the organisation.
        risk = "low" if auth["dmarc"] == "pass" and sender_brand else "unknown"

    return {
        "from_name": from_name,
        "from_address": from_addr,
        "from_domain": from_dom,
        "official_brand_of_sender": sender_brand,
        "claims_to_be": sorted(claimed),
        "reply_to": reply_to,
        "authentication": auth,
        "flags": flags,
        "risk": risk,
    }
