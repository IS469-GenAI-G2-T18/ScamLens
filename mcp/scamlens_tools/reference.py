"""Reference lists the tools compare against: official brand domains and official contacts."""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass
class Brand:
    name: str
    domains: set[str] = field(default_factory=set)
    keywords: set[str] = field(default_factory=set)


@lru_cache(maxsize=1)
def brands() -> dict[str, Brand]:
    """brand name -> Brand, from data/brand_domains.csv."""
    out: dict[str, Brand] = {}
    with open(DATA_DIR / "brand_domains.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            b = out.setdefault(row["brand"], Brand(row["brand"]))
            b.domains.add(row["domain"].strip().lower())
            b.keywords.update(k.strip().lower() for k in row["keywords"].split("|") if k.strip())
    return out


@lru_cache(maxsize=1)
def official_domains() -> dict[str, str]:
    """official registered domain -> brand name."""
    return {d: b.name for b in brands().values() for d in b.domains}


# Singapore domain endings that only vetted organisations can register (SGNIC rules), so any
# domain under them is official even when it is not on our brand list.
RESTRICTED_SG_ENDINGS = {
    ".gov.sg": "Singapore Government",
    ".edu.sg": "Singapore education institution",
}


def official_owner_of_domain(domain: str) -> str | None:
    """Who officially owns this registered domain, if anyone we know of."""
    domain = domain.lower()
    owner = official_domains().get(domain)
    if owner:
        return owner
    return next((name for ending, name in RESTRICTED_SG_ENDINGS.items()
                 if domain == ending[1:] or domain.endswith(ending)), None)


GOVERNMENT = RESTRICTED_SG_ENDINGS[".gov.sg"]
# Names and short forms that only a Singapore government body uses.
_GOVERNMENT_NAMES = re.compile(
    r"\b(?:ministry|government|gov\.sg|singapore customs|customs|police|statutory board"
    r"|moh|mom|moe|mof|mha|mnd|msf|mot|mse|mddi|mccy|mindef|mfa|minlaw|mti"
    r"|ica|hdb|lta|nea|hpb|mas|cpf|iras|spf|scdf|ura|sla|acra|hsa|nparks|pub|imda|csa)\b", re.I)


def is_government(org: str | None) -> bool:
    """A Singapore government body: the shared government sender, a brand whose site is under .gov.sg,
    or a name like "Ministry of Health" or "Singapore Customs"."""
    if not org:
        return False
    if org == GOVERNMENT:
        return True
    b = brands().get(org)
    if b and any(d.endswith(".gov.sg") for d in b.domains):
        return True
    return bool(_GOVERNMENT_NAMES.search(org))


@lru_cache(maxsize=1)
def keyword_to_brand() -> dict[str, str]:
    return {k: b.name for b in brands().values() for k in b.keywords}


def find_brands_in_text(text: str) -> set[str]:
    """Brand names mentioned in free text, e.g. a display name like 'DBS Bank Alerts'."""
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    kw = keyword_to_brand()
    return {kw[t] for t in tokens if t in kw}


@dataclass
class Contact:
    org: str
    kind: str  # phone | sms_sender_id
    value: str
    verified: bool


@lru_cache(maxsize=1)
def official_contacts() -> list[Contact]:
    out = []
    with open(DATA_DIR / "official_contacts.csv", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(Contact(row["org"], row["type"], row["value"].strip(),
                               row["verified"].strip().lower() == "yes"))
    return out


# Where anyone in Singapore can report or ask about a suspected scam.
REPORT_CHANNELS = [
    "ScamShield helpline 1799 (call or WhatsApp) to ask if something is a scam",
    "Report on scamshield.gov.sg or in the ScamShield app",
    "If money was lost: call your bank's hotline at once, then make a police report",
]


def official_contact(org: str | None) -> dict | None:
    """The real website, phone numbers and SMS sender names of `org`, for the user to contact instead."""
    if not org:
        return None
    b = brands().get(org)
    contacts = [c for c in official_contacts() if c.org == org]
    if not b and not contacts:
        return None
    websites = sorted(b.domains, key=lambda d: (not d.endswith(".sg"), len(d))) if b else []
    return {
        "org": org,
        "websites": websites,
        "phones": [c.value for c in contacts if c.kind == "phone"],
        "sms_sender_ids": [c.value for c in contacts if c.kind == "sms_sender_id"],
        "verified": bool(contacts) and all(c.verified for c in contacts),
        "report": REPORT_CHANNELS,
    }
