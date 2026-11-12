"""Link checker: where a link really goes, how old the site is, and whether it copies a brand.

It never loads a page. Short links are expanded by reading only the redirect
headers, and domain age comes from RDAP (the modern WHOIS).
"""
from __future__ import annotations

import ipaddress
import os
import re
import unicodedata
from datetime import date
from urllib.parse import urljoin, urlsplit

import httpx
import tldextract
from rapidfuzz.distance import Levenshtein

from . import blocklists, lookups, site_setup
from .reference import keyword_to_brand, official_domains, official_owner_of_domain

# Offline public-suffix list bundled with tldextract, so no download is needed.
_extract = tldextract.TLDExtract(suffix_list_urls=())

URL_RE = re.compile(
    r"""(?ix)
    (?:https?://[^\s<>"']+)                         # full URL
    | (?:www\.[^\s<>"']+)                           # www.something
    | (?:\b(?:[\w-]+\.)+[a-z¡-￿]{2,}       # bare domain, unicode allowed
        (?:/[^\s<>"']*)?)
    """
)

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rebrand.ly",
    "cutt.ly", "shorturl.at", "rb.gy", "t.ly", "s.id", "tiny.cc", "lnkd.in", "go.gov.sg",
}
# Cheap top-level domains that show up often in scam reports. A weak signal on its own.
RISKY_TLDS = {"top", "xyz", "icu", "click", "buzz", "live", "shop", "online", "site", "vip",
              "cc", "tk", "ml", "ga", "cf", "gq", "rest", "cyou", "sbs", "lol"}
# Letters from other alphabets that look like Latin ones.
CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "ѕ": "s", "і": "i",
    "ј": "j", "ԁ": "d", "ɡ": "g", "ո": "n", "һ": "h", "ӏ": "l", "ｏ": "o", "α": "a", "ο": "o",
    "ν": "v", "ρ": "p", "τ": "t", "ι": "i", "κ": "k",
})
DIGIT_SWAPS = str.maketrans({"0": "o", "1": "l", "3": "e", "5": "s", "7": "t"})

NEW_DOMAIN_DAYS = 30
NEW_CERT_DAYS = 14
YOUNG_DOMAIN_DAYS = 180
MAX_HOPS = 5


def extract_urls(text: str) -> list[str]:
    """All links in a message, including bare ones like bit.ly/abc, in order, without duplicates."""
    seen, out = set(), []
    for m in URL_RE.finditer(text):
        url = m.group(0).rstrip(".,;:!?)]}'\"")
        host = urlsplit(url if "://" in url else "http://" + url).hostname or ""
        if not host or not _extract(host).suffix and not _is_ip(host):
            continue  # "e.g", "a.m" and similar are not links
        if url.lower() not in seen:
            seen.add(url.lower())
            out.append(url)
    return out


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _normalise(url: str) -> str:
    return url if re.match(r"(?i)^https?://", url) else "http://" + url


def _hostname(url: str) -> str:
    host = urlsplit(url).hostname or ""
    try:
        return host.encode("idna").decode("ascii").lower() if not host.isascii() else host.lower()
    except UnicodeError:
        return host.lower()


def registered_domain(host: str) -> str:
    ext = _extract(host)
    return (getattr(ext, "top_domain_under_public_suffix", None) or ext.registered_domain or host).lower()


def is_internal(host: str) -> bool:
    """A host on this computer or a private network. The checker never sends requests there: a message could
    otherwise make it probe the user's router or a cloud metadata address."""
    host = (host or "").lower().rstrip(".")
    if host in ("localhost", "") or host.endswith((".localhost", ".local", ".internal", ".lan", ".home.arpa")):
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified


def expand_redirects(url: str) -> list[str]:
    """Follow redirects using headers only. Returns the chain, starting with `url`. Stops before an internal host."""
    def fetch():
        chain = [url]
        if is_internal(urlsplit(url).hostname or ""):
            return chain
        with httpx.Client(follow_redirects=False, timeout=5.0,
                          headers={"User-Agent": "ScamLens-link-checker/0.1"}) as client:
            current = url
            for _ in range(MAX_HOPS):
                if is_internal(urlsplit(current).hostname or ""):
                    break
                resp = client.head(current)
                if resp.status_code in (403, 405):  # some shorteners refuse HEAD
                    with client.stream("GET", current) as r:  # headers only; body never read
                        resp = r
                if resp.status_code not in (301, 302, 303, 307, 308) or "location" not in resp.headers:
                    break
                current = urljoin(current, resp.headers["location"])
                chain.append(current)
        return chain

    return lookups.lookup("redirect", url, fetch) or [url]


def domain_registered_on(domain: str) -> date | None:
    """Registration date from RDAP, or None if the registry doesn't say."""
    def fetch():
        resp = httpx.get(f"https://rdap.org/domain/{domain}", follow_redirects=True, timeout=8.0)
        resp.raise_for_status()
        for event in resp.json().get("events", []):
            if event.get("eventAction") == "registration":
                return event["eventDate"][:10]
        return None

    value = lookups.lookup("rdap", domain, fetch)
    return date.fromisoformat(value) if value else None


def skeleton(name: str) -> str:
    """What a name looks like to a human: other-alphabet letters and digit swaps mapped to Latin."""
    name = unicodedata.normalize("NFKC", name).lower().translate(CONFUSABLES)
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    return name.translate(DIGIT_SWAPS)


def lookalike_of(host: str) -> tuple[str | None, list[str]]:
    """(brand it imitates, reasons), or (None, []) if it imitates nothing on our list."""
    reg = registered_domain(host)
    if reg in official_domains():
        return None, []

    reasons: list[str] = []
    unicode_host = host
    if "xn--" in host:
        try:
            unicode_host = host.encode("ascii").decode("idna")
            reasons.append(f"uses punycode; displays as '{unicode_host}'")
        except UnicodeError:
            reasons.append("uses punycode")

    unicode_reg = registered_domain(unicode_host)
    sk_reg = skeleton(unicode_reg)
    name, *_ = unicode_reg.split(".")
    sk_name = skeleton(name)

    for official, brand in official_domains().items():
        off_name = official.split(".")[0]
        if sk_reg == official or (sk_name == off_name and unicode_reg != official):
            if sk_reg == official:
                reasons.append(f"looks identical to {official} once look-alike characters are swapped")
            else:
                reasons.append(f"same name as {official} but a different ending")
            return brand, reasons
        if len(off_name) >= 5 and 1 <= Levenshtein.distance(sk_name, off_name) <= 2:
            reasons.append(f"spelled almost like {official}")
            return brand, reasons

    raw = unicode_host.lower()
    tokens = [skeleton(t) for t in re.split(r"[-_.]+", raw)] + re.split(r"[-_.0-9]+", raw)
    for token in dict.fromkeys(tokens):
        brand = keyword_to_brand().get(token)
        if brand:
            reasons.append(f"contains the brand name '{token}' but is not an official {brand} domain")
            return brand, reasons
    return None, reasons


def _blocklist_mode() -> str:
    """SCAMLENS_BLOCKLISTS: 'on' (default), 'off' (our checks only) or 'only' (blocklists only).
    'off' and 'only' exist for the report's comparison experiment."""
    return os.getenv("SCAMLENS_BLOCKLISTS", "on").lower()


def check_url(url: str) -> dict:
    chain = expand_redirects(_normalise(url))
    final = chain[-1]
    host = _hostname(final)
    reg = registered_domain(host)
    start_host = _hostname(_normalise(url))
    first_reg = registered_domain(start_host)
    flags: list[str] = []
    deceptive = False   # a trick no genuine sender uses, which makes the link high risk by itself

    official_brand = official_owner_of_domain(reg)
    # A link that starts on a site nobody we know owns and only then redirects to an official one is not an official
    # link: the redirect can be shown to our checker and a different page to the user. Short links and redirects
    # within one organisation (gov.sg -> www.gov.sg, shopee.com -> shopee.sg) are fine.
    start_owner = official_owner_of_domain(first_reg)
    from_unofficial = bool(official_brand) and first_reg != reg and first_reg not in SHORTENERS and \
        start_owner != official_brand and not _is_ip(start_host)
    if from_unofficial:
        flags.append(f"starts at {first_reg}, which is not an official site, and only then redirects to "
                     f"{official_brand}'s {reg}")
        official_brand = None
    # Who to judge: the site the link really starts at when that is the unofficial part, else where it ends up.
    judged_host, judged_reg = (start_host, first_reg) if from_unofficial else (host, reg)

    userinfo = urlsplit(_normalise(url)).username
    if userinfo:
        # https://dbs.com.sg@evil.co/login reads as dbs.com.sg but goes to evil.co.
        flags.append(f"hides its real address: everything before the '@' ('{userinfo}') is ignored, and the link "
                     f"goes to {start_host}")
        deceptive = True

    if first_reg in SHORTENERS:
        flags.append(f"short link that hides its destination ({first_reg})")
    # http -> https and adding "www." stay on the same site, as almost every real site does. Only hops that move
    # to another site count: passing through one or more sites on the way is how scam links hide where they go.
    sites = [registered_domain(_hostname(u)) for u in chain]
    other_sites = sum(1 for a, b in zip(sites, sites[1:]) if a != b)
    if other_sites >= 2:
        flags.append(f"redirects through {other_sites} different sites before arriving")
    if _is_ip(host):
        flags.append("points to a raw IP address instead of a name")

    imitated, reasons = (None, []) if official_brand else lookalike_of(judged_host)
    flags.extend(reasons)

    tld = judged_reg.rsplit(".", 1)[-1]
    if not official_brand and tld in RISKY_TLDS:
        flags.append(f"cheap '.{tld}' ending often used in scams")

    registered = None if _is_ip(judged_host) else domain_registered_on(judged_reg)
    age_days = (lookups.today() - registered).days if registered else None
    if age_days is not None and age_days < NEW_DOMAIN_DAYS:
        flags.append(f"domain registered only {age_days} days ago")
    elif age_days is not None and age_days < YOUNG_DOMAIN_DAYS:
        flags.append(f"domain is fairly new ({age_days} days old)")

    mail = cert_on = cert_age = None
    if not official_brand and not _is_ip(judged_host) and not is_internal(judged_host):
        mail = site_setup.has_mail_server(judged_reg)
        if mail is False:
            flags.append("domain has no email set up, common for throwaway sites")
        cert_on = site_setup.first_certificate_on(judged_reg)
        cert_age = (lookups.today() - cert_on).days if cert_on else None
        if cert_age is not None and cert_age < NEW_CERT_DAYS:
            flags.append(f"first security certificate issued only {cert_age} days ago")

    mode = _blocklist_mode()
    lists = blocklists.check(final) if mode != "off" else {}
    listed = [f"reported as malicious by {name.replace('_', ' ')} ({v.split(': ', 1)[1]})"
              for name, v in lists.items() if v.startswith("listed")]

    if mode == "only":
        flags = listed
        risk = "high" if listed else "unknown"
    else:
        flags.extend(listed)
        new_site = (age_days is not None and age_days < NEW_DOMAIN_DAYS) or \
                   (cert_age is not None and cert_age < NEW_CERT_DAYS)
        if listed or deceptive:
            risk = "high"
        elif official_brand:
            risk = "low"
        elif imitated or new_site:
            risk = "high"
        elif flags:
            risk = "medium"
        elif age_days is None:
            risk = "unknown"
        else:
            risk = "low"

    return {
        "url": url,
        "final_url": final,
        "redirect_chain": chain,
        "domain": reg,
        "official_brand": official_brand,
        "imitates_brand": imitated,
        "registered_on": registered.isoformat() if registered else None,
        "domain_age_days": age_days,
        "has_mail_server": mail,
        "first_certificate_on": cert_on.isoformat() if cert_on else None,
        "blocklists": lists,
        "flags": flags,
        "risk": risk,
    }


def check_links(text: str) -> dict:
    """Check every link found in `text` (a whole message or a single URL)."""
    urls = extract_urls(text)
    results = [check_url(u) for u in urls]
    order = {"high": 3, "medium": 2, "unknown": 1, "low": 0}
    worst = max((r["risk"] for r in results), key=order.get, default="none")
    return {"links_found": len(results), "overall_risk": worst, "links": results}
