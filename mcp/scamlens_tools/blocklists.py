"""Known-bad link lookups: Google Safe Browsing and URLhaus (abuse.ch).

Both only know links that someone has already reported, so a brand-new scam
site is usually "not listed". Treat a hit as strong evidence and a miss as no
evidence either way.

Keys (both free) go in environment variables; a missing key means "not checked":
  GOOGLE_SAFE_BROWSING_KEY   https://developers.google.com/safe-browsing/v4/get-started
  URLHAUS_AUTH_KEY           https://auth.abuse.ch/
"""
from __future__ import annotations

import os

import httpx

from . import lookups

SAFE_BROWSING_URL = "https://safebrowsing.googleapis.com/v4/threatMatches:find"
URLHAUS_URL = "https://urlhaus-api.abuse.ch/v1/url/"
THREAT_TYPES = ["MALWARE", "SOCIAL_ENGINEERING", "UNWANTED_SOFTWARE", "POTENTIALLY_HARMFUL_APPLICATION"]


def safe_browsing(url: str) -> str:
    """'listed: <threat type>', 'not listed', 'not checked' (no key) or 'unknown' (lookup failed)."""
    key = os.getenv("GOOGLE_SAFE_BROWSING_KEY")
    if not key and lookups.mode() != "replay":
        return "not checked"

    def fetch():
        body = {
            "client": {"clientId": "scamlens", "clientVersion": "0.1"},
            "threatInfo": {"threatTypes": THREAT_TYPES, "platformTypes": ["ANY_PLATFORM"],
                           "threatEntryTypes": ["URL"], "threatEntries": [{"url": url}]},
        }
        resp = httpx.post(SAFE_BROWSING_URL, params={"key": key}, json=body, timeout=8.0)
        resp.raise_for_status()
        matches = resp.json().get("matches", [])
        return f"listed: {matches[0]['threatType'].lower()}" if matches else "not listed"

    return lookups.lookup("safebrowsing", url, fetch) or ("not checked" if not key else "unknown")


def urlhaus(url: str) -> str:
    """'listed: <threat>', 'not listed', 'not checked' (no key) or 'unknown' (lookup failed)."""
    key = os.getenv("URLHAUS_AUTH_KEY")
    if not key and lookups.mode() != "replay":
        return "not checked"

    def fetch():
        resp = httpx.post(URLHAUS_URL, data={"url": url}, headers={"Auth-Key": key or ""}, timeout=8.0)
        resp.raise_for_status()
        data = resp.json()
        if data.get("query_status") == "ok":
            return f"listed: {data.get('threat') or 'malicious'}"
        if data.get("query_status") == "no_results":
            return "not listed"
        return None

    return lookups.lookup("urlhaus", url, fetch) or ("not checked" if not key else "unknown")


def check(url: str) -> dict[str, str]:
    return {"google_safe_browsing": safe_browsing(url), "urlhaus": urlhaus(url)}
