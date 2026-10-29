"""How a website is set up: does it handle email, and when did it first get a security certificate?

Throwaway scam sites are often set up in a hurry: no mail server, and an
HTTPS certificate issued in the last few days. Real businesses usually have
both mail and certificates going back years. Both are weak signals on their own.
"""
from __future__ import annotations

from datetime import date

import dns.exception
import dns.resolver
import httpx

from . import lookups


def has_mail_server(domain: str) -> bool | None:
    """True/False if the domain does/doesn't accept email, None if the lookup failed."""
    def fetch():
        try:
            dns.resolver.resolve(domain, "MX", lifetime=5.0)
            return "yes"
        except (dns.resolver.NoAnswer, dns.resolver.NXDOMAIN):
            return "no"
        except dns.exception.DNSException:
            return None

    value = lookups.lookup("mx", domain, fetch)
    return None if value is None else value == "yes"


def first_certificate_on(domain: str) -> date | None:
    """Date of the earliest public HTTPS certificate for the domain (from crt.sh logs)."""
    def fetch():
        resp = httpx.get("https://crt.sh/", params={"q": domain, "output": "json"}, timeout=15.0)
        resp.raise_for_status()
        dates = [c["not_before"][:10] for c in resp.json() if c.get("not_before")]
        return min(dates) if dates else None

    value = lookups.lookup("crtsh", domain, fetch)
    return date.fromisoformat(value) if value else None
