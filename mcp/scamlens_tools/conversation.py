"""Conversation checker: finds how a chat moves toward a scam, across many messages.

Job, investment, romance and impersonation scams look harmless one message at a time.
What gives them away is the order of events: a friendly start, an offer, a move to another app,
then a request for money or codes. This checker marks where each of those signals first
appears and matches the sequence against the common scam patterns in Singapore.

It only reads wording, so finding nothing does not mean the chat is safe.
"""
from __future__ import annotations

import re

# signal -> (plain-language label, regex). Matched case-insensitively per line.
SIGNALS: dict[str, tuple[str, str]] = {
    "unsolicited_contact": ("unexpected first contact",
        r"\bwrong number\b|\bsorry,? (?:i|who) |\bis this \w+\??$|\bgot your (?:number|contact)\b|"
        r"\b(?:found|saw) your (?:profile|resume|cv)\b|\bhr (?:manager|team|department)\b|\brecruit"),
    "rapport": ("building trust or affection",
        r"\b(?:dear|honey|babe|sweetheart|my love|miss you|trust me|my friend)\b|\bwe are (?:like )?family\b"),
    "move_off_platform": ("asks to move to another app",
        r"\b(?:add|contact|message|chat with) (?:me|us|my \w+) (?:on|via|at) (?:telegram|whatsapp|line|wechat|signal)\b|"
        r"\bt\.me/|\bwa\.me/|\bswitch to (?:telegram|whatsapp)\b"),
    "easy_money_offer": ("offer of easy money",
        r"\b(?:earn|make) (?:\$|s\$|sgd)?\s?\d|\bcommission\b|\bpart[- ]time\b|\bwork from home\b|\bdaily (?:pay|income|salary)\b|"
        r"\bguaranteed (?:return|profit|income)s?\b|\b\d+\s?% (?:return|profit)\b|\bpassive income\b|\bno experience\b"),
    "simple_tasks": ("simple online tasks",
        r"\b(?:like|follow|subscribe|rate|review) (?:\w+ )?(?:videos?|products?|hotels?|apps?|channels?)\b|"
        r"\bcomplete (?:the )?(?:tasks?|orders?|missions?)\b|\btask (?:list|group)\b|\bboost (?:sales|ratings?)\b"),
    "investment": ("investment pitch",
        r"\b(?:invest(?:ment|ing)?|trading platform|forex|stocks? tips?|trading mentor|signals? group|portfolio)\b"),
    "crypto": ("cryptocurrency",
        r"\b(?:usdt|bitcoin|btc|crypto(?:currency)?|eth|wallet address|binance)\b"),
    "authority": ("claims to be police or a government agency",
        r"\b(?:police|interpol|customs|court|warrant|arrest(?:ed)?|investigation|money laundering|case number|"
        r"police officer|(?-i:SPF|MAS|MOM|ICA|CAD))\b"),
    "payment_request": ("asks for money",
        # Requests only: "You made a PayNow transfer of SGD 45" or "salary deposit of $" is a notification.
        r"\b(?:(?<!made a )(?<!your )transfer(?!red\b|s\b| of\b)|(?:make|do|send) a (?:paynow |bank )?transfer|top[- ]?up|"
        r"deposit(?!ed\b| of \S+ (?:was|has|is) (?:been )?(?:received|credited|made))|"
        r"pay (?:a |the )?(?:fee|tax|deposit)|send (?:me |us )?(?:\$|s\$|sgd|money)|"
        r"activation fee|processing fee|release fee|unlock (?:your )?(?:funds|earnings|account)|withdrawal fee|"
        r"paynow (?:to|me)|paynow (?:\$|s\$|sgd ?)?\d|gift cards?)"),
    "credentials_request": ("asks for codes or login details",
        r"\b(?:otp|one[- ]time (?:password|pin)|singpass|cvv|card (?:number|details)|2fa|verification code|"
        r"(?:your|send|give|share|key in|enter|provide) (?:me |us )?(?:your )?(?:password|pin|login)|"
        r"approve (?:the )?(?:login|request|notification))\b"),
    "remote_access": ("asks to install an app or give screen access",
        r"\b(?:anydesk|teamviewer|rustdesk|\.apk\b|download (?:this|our|the) app|install (?:this|our|the) app|share (?:your )?screen)"),
    "urgency": ("pressure to act fast",
        r"\b(?:urgent(?:ly)?|immediately|right now|within \d+ ?(?:min(?:ute)?s?|h(?:ours?|rs?)?)|last chance|expires? (?:today|soon)|"
        r"limited (?:slots?|time))\b"),
    "secrecy": ("asks to keep it secret",
        r"\b(?:don'?t|do not) (?:tell|inform|share with) (?:anyone|your (?:family|bank|friends?))|keep (?:this|it) (?:a )?(?:secret|confidential|between us)\b|"
        r"\bconfidential (?:case|investigation)\b"),
    "prize": ("unexpected prize or refund",
        r"\byou (?:have )?won\b|\b(?:lucky draw|prize|reward|refund) (?:is )?(?:waiting|pending|approved)\b|\bclaim (?:your )?(?:prize|reward|refund)\b"),
}

# Common Singapore scam types, as the signals that together make them.
# A pattern matches when all of `needs` appear and at least one of `any_of` does.
PATTERNS = [
    ("job_scam", "Job scam: easy online tasks, then deposits to 'unlock' earnings",
        {"needs": ["payment_request"], "any_of": ["simple_tasks", "easy_money_offer"]}),
    ("investment_scam", "Investment scam: promised returns, then payments into a platform or crypto wallet",
        {"needs": ["payment_request"], "any_of": ["investment", "crypto"]}),
    ("government_impersonation", "Government official impersonation: 'police' or an agency demands money or details",
        {"needs": ["authority"], "any_of": ["payment_request", "credentials_request", "secrecy", "remote_access"]}),
    ("romance_scam", "Romance or friendship scam: trust is built, then money is asked for",
        {"needs": ["rapport", "payment_request"], "any_of": ["rapport"]}),
    ("phishing", "Phishing: pressure to hand over codes or login details",
        {"needs": ["credentials_request"], "any_of": ["urgency", "prize", "authority", "unsolicited_contact"]}),
    ("malware_scam", "Malware scam: asks to install an app or share the screen",
        {"needs": ["remote_access"], "any_of": list(SIGNALS)}),
    ("prize_scam", "Prize or refund scam: a reward that needs a fee or details first",
        {"needs": ["prize"], "any_of": ["payment_request", "credentials_request"]}),
]

_COMPILED = {k: re.compile(rx, re.I) for k, (_, rx) in SIGNALS.items()}
_ASKS = {"payment_request", "credentials_request", "remote_access"}

# Wording that mentions codes or transfers without asking for them, as genuine banks write it:
# "Never share your OTP", "IT will never ask for your password", "Did you just try to transfer SGD 500?".
# Only that clause is set aside (up to the next comma or full stop), so a request later in the line still counts.
_NOT_A_REQUEST = re.compile(
    r"\b(?:never|do not|don'?t|will not|won'?t)\s+(?:\w+\s+){0,2}?"
    r"(?:share|give|reveal|disclose|tell|ask(?: you)? for|send|key in|enter)\b[^,.;!?\n]*"
    r"|\bdid you (?:just )?(?:try to |attempt to |make |initiate |request )?[^.!?\n]*\?", re.I)


def _quote(line: str, limit: int = 120) -> str:
    line = line.strip()
    return line if len(line) <= limit else line[: limit - 1] + "…"


def check_conversation(text: str) -> dict:
    """Find scam signals in a chat or message thread, in the order they first appear."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    found: dict[str, dict] = {}
    for i, line in enumerate(lines, start=1):
        asks_in = _NOT_A_REQUEST.sub(" ", line)
        for key, rx in _COMPILED.items():
            if key not in found and rx.search(asks_in if key in _ASKS else line):
                found[key] = {"signal": key, "meaning": SIGNALS[key][0], "first_seen_line": i, "quote": _quote(line)}

    timeline = sorted(found.values(), key=lambda s: s["first_seen_line"])
    keys = set(found)
    patterns = [
        {"pattern": name, "description": desc,
         "signals": [k for k in rule["needs"] + rule["any_of"] if k in keys]}
        for name, desc, rule in PATTERNS
        if all(k in keys for k in rule["needs"]) and any(k in keys for k in rule["any_of"])
    ]
    for p in patterns:
        p["signals"] = list(dict.fromkeys(p["signals"]))

    asks = [s for s in timeline if s["signal"] in _ASKS]
    setup = [s for s in timeline if s["signal"] not in _ASKS | {"urgency"}]
    escalates = bool(asks and setup and setup[0]["first_seen_line"] < asks[0]["first_seen_line"])

    if patterns and asks:
        risk = "high"
    elif patterns or asks or len(found) >= 3:
        risk = "medium"
    else:
        risk = "unknown"  # wording alone found nothing; that is not proof of safety

    return {
        "lines_read": len(lines),
        "signals": timeline,
        "matched_patterns": patterns,
        "escalates_to_a_request": escalates,
        "first_request": asks[0] if asks else None,
        "risk": risk,
        "note": "Reads wording only. Check any links, numbers and payment details separately."
                + (" Only one message was given: this check is built for conversations, so judge a single "
                   "message by what it asks you to do." if len(lines) == 1 else ""),
    }
