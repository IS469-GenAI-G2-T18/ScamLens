"""Adapters from the checkers to the tool shapes agreed in CONTRACTS.md.

Every function returns {"ok": True, ...contract fields..., ...extra detail...}.
Extra fields are allowed by the contract; renaming or removing contract fields is not.
"""
from __future__ import annotations

import re
from email.utils import parseaddr
from urllib.parse import urlsplit

from . import link_checker
from .email_checker import FREE_MAIL, check_email
from .link_checker import SHORTENERS, check_url, lookalike_of, registered_domain
from .reference import brands, find_brands_in_text, official_contact, official_owner_of_domain
from .sender_checker import check_sender as _check_phone_or_id
from .quick_score import quick_score


def _official_owner(domain: str) -> str | None:
    return official_owner_of_domain(domain) if domain else None


def _main_domain(brand: str) -> str:
    """The domain to name when a site imitates `brand` (prefer a .sg one)."""
    domains = sorted(brands()[brand].domains, key=lambda d: (not d.endswith(".sg"), len(d)))
    return domains[0]


def _link_unchecked(r: dict, shortener: bool) -> list[str]:
    """What this check could not find out, so the agent never reads a gap as "safe"."""
    gaps = []
    if shortener and len(r["redirect_chain"]) == 1:
        gaps.append("where the short link really leads (it could not be opened)")
    if r["domain_age_days"] is None:
        gaps.append("when the domain was registered")
    if not r["official_brand"]:
        if r["has_mail_server"] is None:
            gaps.append("whether the domain handles email")
        if r["first_certificate_on"] is None:
            gaps.append("when the site got its first security certificate")
    skipped = [k.replace("_", " ") for k, v in r["blocklists"].items() if not str(v).startswith(("listed", "not listed"))]
    if skipped:
        gaps.append("known-bad link lists: " + ", ".join(skipped))
    return gaps


def link(url: str) -> dict:
    original_host = urlsplit(url if "://" in url else "http://" + url).hostname or ""
    if not original_host:
        return {"ok": False, "error": f"Could not read a domain from {url!r}"}
    r = check_url(url)
    final_host = urlsplit(r["final_url"]).hostname or ""
    reasons = [f for f in r["flags"] if "brand" in f or "look" in f or "spelled" in f or "punycode" in f
               or "same name" in f]
    return {
        "ok": True,
        # contract fields, describing where the link really goes
        "domain": final_host.lower(),
        "registered_domain": r["domain"],
        "is_official": r["official_brand"] is not None,
        "official_owner": r["official_brand"],
        "lookalike_of": _main_domain(r["imitates_brand"]) if r["imitates_brand"] else None,
        "lookalike_reason": "; ".join(reasons) or None,
        "contains_non_ascii": not original_host.isascii() or "xn--" in original_host.lower(),
        "is_shortener": registered_domain(original_host.lower()) in SHORTENERS,
        "age_days": r["domain_age_days"],
        # extra detail
        "original_domain": original_host.lower(),
        "final_url": r["final_url"],
        "redirect_chain": r["redirect_chain"],
        "registered_on": r["registered_on"],
        "has_mail_server": r["has_mail_server"],
        "first_certificate_on": r["first_certificate_on"],
        "blocklists": r["blocklists"],
        "flags": r["flags"],
        "risk": r["risk"],
        # what to tell the user: the real contacts of the brand being imitated (or of the official owner)
        "official_contact": official_contact(r["imitates_brand"] or r["official_brand"]),
        "could_not_check": _link_unchecked(r, registered_domain(original_host.lower()) in SHORTENERS),
    }


def _email_sender(sender: str) -> dict:
    display, address = parseaddr(sender)
    if not address and "@" in sender:
        address = sender.strip()
    domain = registered_domain(address.rsplit("@", 1)[-1].lower()) if "@" in address else ""
    owner = _official_owner(domain)
    claimed = sorted(find_brands_in_text(display))
    claimed_org = claimed[0] if claimed else None
    imitated, reasons = lookalike_of(domain) if domain and not owner else (None, [])
    flags = []
    if claimed_org and owner != claimed_org:
        where = "a free email account" if domain in FREE_MAIL else domain
        flags.append(f"display name claims {claimed_org} but the address is {where}")
    if imitated:
        flags.append(f"sender domain imitates {imitated}: " + "; ".join(reasons))
    return {
        "ok": True, "type": "email",
        "display_name": display, "address": address, "domain": domain,
        "is_official": owner is not None, "official_owner": owner,
        "claimed_org": claimed_org,
        "display_name_mismatch": bool(claimed_org and owner != claimed_org),
        "is_free_mail": domain in FREE_MAIL,
        "lookalike_of": imitated,
        "flags": flags,
        "risk": "high" if flags else ("low" if owner else "unknown"),
        "official_contact": official_contact(claimed_org or owner),
    }


def _not_a_sender_name(sender: str) -> bool:
    """SMS sender names are short labels ("OCBC", "gov.sg", "Ninja Van"), never directions or sentences."""
    return any(c in sender for c in "<>") or len(sender.split()) >= 3


def sender(sender: str, channel: str = "sms", claimed_org: str = "") -> dict:
    sender = sender.strip()
    if not sender:
        return {"ok": False, "error": "No sender given"}
    if channel == "email" or "@" in sender:
        return _email_sender(sender)

    looks_like_phone = bool(re.fullmatch(r"[+\d\s()\-]{3,}", sender))
    if channel == "chat" and not looks_like_phone:
        return {
            "ok": True, "type": "contact_name", "name": sender,
            "is_registered": None, "official_owner": None,
            "notes": "A chat contact name is chosen by the user or sender and cannot be verified. "
                     "This is neither a warning sign nor proof of safety.",
        }

    if not looks_like_phone and _not_a_sender_name(sender):
        # e.g. "OCBC website > Contact us" lifted from the message body. Checking it would report
        # "not one of OCBC's sender names", which reads like an impostor. ok=False: nothing to cite.
        return {"ok": False, "error": f"'{sender}' is not a sender name or phone number. Use check_sender only on "
                                      "the sender shown to the user and on numbers or emails in the harness notes."}

    r = _check_phone_or_id(sender, claimed_org)
    owner = r.get("official_owner")
    out = {"ok": True, "type": "phone" if r["kind"] == "phone" else "sms_sender_id", **r}
    out.pop("kind", None)
    if r["kind"] == "phone":
        out["is_official"] = owner is not None
        out["is_overseas"] = bool(r.get("country")) and r.get("country") != "SG"
        if not claimed_org and owner is None and r.get("valid"):
            out["could_not_check"] = out.get("could_not_check", []) + [
                "who the number belongs to: it is not on our official list, "
                "and no organisation was named to compare it with"]
    else:
        # None = not on our list and nothing suspicious about the name: we can't tell either way.
        out["is_registered"] = True if owner else (None if r["risk"] == "unknown" else False)
    out["official_contact"] = official_contact(r.get("claimed_org") or owner)
    return out


def email_headers(headers: str) -> dict:
    if not headers or ":" not in headers:
        return {"ok": False, "error": "No email headers given"}
    r = check_email(headers if "\n\n" in headers else headers + "\n\n")
    reply_dom = registered_domain(r["reply_to"][0].rsplit("@", 1)[-1].lower()) if r["reply_to"] else None
    rp = parseaddr(re.search(r"(?im)^Return-Path:\s*(.+)$", headers).group(1))[1] \
        if re.search(r"(?im)^Return-Path:", headers) else ""
    rp_dom = registered_domain(rp.rsplit("@", 1)[-1].lower()) if "@" in rp else None
    auth = {k: ("none" if v == "missing" else v) for k, v in r["authentication"].items()}
    return {
        "ok": True,
        "from_domain": r["from_domain"] or None,
        "reply_to_domain": reply_dom,
        "return_path_domain": rp_dom,
        "reply_to_mismatch": bool(reply_dom and r["from_domain"] and reply_dom != r["from_domain"]),
        "spf": auth["spf"], "dkim": auth["dkim"], "dmarc": auth["dmarc"],
        "from_is_official": r["official_brand_of_sender"] is not None,
        "from_name": r["from_name"],
        "claims_to_be": r["claims_to_be"],
        "flags": r["flags"],
        "risk": r["risk"],
    }


__all__ = ["link", "sender", "email_headers", "quick_score", "link_checker"]
