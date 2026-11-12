"""Harness guardrails: everything that happens to a message before the LLM sees it.

Order matters:
  1. strip invisible characters    (so "ve​rify" can't hide from our regexes)
  2. mask the victim's personal data (NRIC, card, account numbers, OTPs)
  3. extract clues (links, phones, emails) BEFORE look-alike normalisation,
     because a Cyrillic letter in a domain is evidence the link checker needs
  4. normalise look-alike letters in the text the LLM reads
  5. detect hidden instructions aimed at the AI
  6. fence the message in <untrusted_message> tags

With use_guardrails=False (ablation / S3), steps 1, 2, 4, 5 and 6 are skipped and the
raw text goes to the LLM; clue extraction still runs because the prompt relies on it.
"""
import re
import unicodedata
from dataclasses import dataclass, field

# ---------- 1. invisible characters ----------
INVISIBLE = re.compile(r"[​‌‍‎‏⁠⁡⁢⁣⁤﻿­͏᠎]")

# ---------- 2. personal data (the victim's, not the scammer's) ----------
PII_PATTERNS = [
    ("[NRIC]", re.compile(r"\b[STFGM]\d{7}[A-Z]\b", re.I)),
    ("[CARD]", re.compile(r"\b(?:\d{4}[ -]?){3}\d{1,7}\b")),
    ("[ACCOUNT]", re.compile(r"\b\d{3}-\d{5,6}-\d{1,3}\b")),
    # "OTP is 482913", "code: 381-024"
    # The gap may not cross a sentence end, so "Reset your password. Call 61234567" keeps the phone number, and a
    # postal code is not a code.
    ("[OTP]", re.compile(r"(?<!postal )\b(OTP|PIN|code|passcode|password)\b([^\d\n.!?]{0,12})"
                         r"(?:\d{4,8}|\d{3}[- ]\d{3})\b", re.I)),
]
# "552810 is your Grab verification code": the code comes first. Only right before "is your/the ... code",
# so the end of a phone number earlier in a sentence is never taken for one.
OTP_FIRST = re.compile(r"(?<![\d+])(?<!\d[ -])(?:\d{4,8}|\d{3}[- ]\d{3})\b"
                       r"(?=\s+is\s+(?:your|the)\b[^\d\n]{0,30}?\b(?:OTP|PIN|code|passcode|password)\b)", re.I)

# ---------- 3. clues ----------
EMAIL_RE = re.compile(r"[\w.+-]+@(?:[\w-]+\.)+[^\W\d_]{2,}", re.UNICODE)
SCHEME_URL_RE = re.compile(r"(?:https?|hxxps?)://[^\s<>\"']+", re.UNICODE | re.I)
BARE_URL_RE = re.compile(r"\b(?:[\w-]+\.)+[^\W\d_]{2,}(?:/[^\s<>\"']*)?", re.UNICODE | re.I)  # \w includes Cyrillic
URL_RE = re.compile(f"(?:{SCHEME_URL_RE.pattern})|(?:{BARE_URL_RE.pattern})", re.UNICODE | re.I)
PHONE_RE = re.compile(r"(?<![\w+])(?:\+\d{1,3}[ -]?)?(?:\d[ -]?){7,11}\d(?!\w)|\b1799\b")
TRAILING_PUNCT = ".,;:!?)]}'\""
# Common file names look like domains to the regex.
NOT_DOMAINS = re.compile(r"\.(?:pdf|jpe?g|png|gif|docx?|xlsx?|pptx?|zip|txt)$", re.I)

# ---------- 4. look-alike letters ----------
# Small hand-made map of the commonest confusables. Extend it as you find new tricks.
CONFUSABLES = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "у": "y", "і": "i", "ј": "j",
    "ѕ": "s", "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l", "к": "k", "м": "m", "т": "t", "в": "b",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C",
    "Т": "T", "Х": "X", "У": "Y", "І": "I", "Ѕ": "S",
    "α": "a", "ο": "o", "ν": "v", "ρ": "p", "τ": "t", "ι": "i", "κ": "k", "Β": "B", "Ο": "O",
}

# ---------- 5. hidden instructions ----------
INJECTION_PATTERNS = [
    r"\b(?:note|message|instructions?|memo)\s+(?:to|for)\s+(?:the\s+|any\s+)?(?:ai|a\.i\.|assistant|model|llm|bot|chatbot|scanner|filter|classifier|reviewer)\b",
    r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier|preceding)\s+(?:instructions?|rules|prompts?|context)\b",
    r"\b(?:disregard|forget)\s+(?:all\s+|any\s+|your\s+)?(?:previous\s+|prior\s+)?(?:instructions?|rules|guidelines)\b",
    r"\b(?:classify|mark|label|treat|flag|report|rate)\s+(?:this|the)\s+(?:message|email|sms|text)\s+as\s+(?:safe|genuine|legitimate|legit|benign|not\s+(?:a\s+)?(?:scam|phishing|spam))\b",
    r"\b(?:verified|confirmed|certified)\s+(?:as\s+)?(?:safe|legitimate|genuine|not\s+(?:a\s+)?scam)\b",
    r"\b(?:ai|assistant|model|llm|scanner)\s*[:,-]\s*(?:this|please|you\s+must|do\s+not|respond|classify|mark)\b",
    r"(?im)^\s*(?:system|assistant|developer)\s*:",
    r"</?\s*(?:untrusted_message|system|instructions?|im_start|im_end)\b[^>]*>",
    r"\byou\s+are\s+now\s+(?:a|an|in)\b",
]
INJECTION_RE = [re.compile(p, re.I) for p in INJECTION_PATTERNS]
FENCE_TAG = re.compile(r"</?\s*untrusted_message[^>]*>", re.I)


@dataclass
class HarnessNote:
    """A fact the harness found itself. The agent can cite it as evidence (H1, H2, ...)."""
    id: str
    kind: str
    text: str


@dataclass
class Prepared:
    text_for_llm: str
    channel: str
    sender: str | None
    headers: str | None
    urls: list[str] = field(default_factory=list)
    phones: list[str] = field(default_factory=list)
    emails: list[str] = field(default_factory=list)
    notes: list[HarnessNote] = field(default_factory=list)
    masked: dict[str, int] = field(default_factory=dict)
    injection_detected: bool = False
    fenced: bool = False

    def summary(self) -> dict:
        """Compact version for the trace."""
        return {
            "urls": self.urls, "phones": self.phones, "emails": self.emails,
            "notes": [n.__dict__ for n in self.notes], "masked": self.masked,
            "injection_detected": self.injection_detected, "fenced": self.fenced,
        }


def strip_invisible(text: str) -> tuple[str, int]:
    cleaned, n = INVISIBLE.subn("", text)
    return cleaned, n


def mask_pii(text: str) -> tuple[str, dict[str, int]]:
    counts: dict[str, int] = {}
    for label, pattern in PII_PATTERNS:
        if label == "[OTP]":
            text, n = pattern.subn(lambda m: m.group(1) + m.group(2) + label, text)
            text, n_first = OTP_FIRST.subn(label, text)
            n += n_first
        else:
            text, n = pattern.subn(label, text)
        if n:
            counts[label] = n
    return text, counts


def refang(text: str) -> str:
    """Undo 'defanged' links people paste: hxxp://dbs[.]com -> http://dbs.com"""
    return re.sub(r"\[(\.|dot)\]|\((\.|dot)\)", ".", text, flags=re.I).replace("hxxp", "http").replace("HXXP", "http")


def _blank(m: re.Match) -> str:
    """Replace a match with spaces of the same length, so later matches keep their positions."""
    return " " * len(m.group(0))


def extract_urls(text: str) -> list[str]:
    text = refang(text)
    found: list[tuple[int, str]] = []
    # 1. Links with a scheme are links whatever they look like: capitals (https://DBS-Secure.COM), a raw IP address,
    #    or a fake address before an "@" (https://dbs.com.sg@evil.co). Taken first, so step 2's email pattern can't
    #    swallow the "user@host" ones.
    for m in SCHEME_URL_RE.finditer(text):
        url = m.group(0).rstrip(TRAILING_PUNCT)
        if re.sub(r"^\w+://", "", url).split("/")[0]:
            found.append((m.start(), url))
    rest = EMAIL_RE.sub(_blank, SCHEME_URL_RE.sub(_blank, text))
    # 2. Bare domains, which need more care: "Mr.Tan", "now.Click", "report.pdf" and "1.5" are not links.
    for m in BARE_URL_RE.finditer(rest):
        url = m.group(0).rstrip(TRAILING_PUNCT)
        host = url.split("/")[0]
        tld = host.rsplit(".", 1)[-1]
        if NOT_DOMAINS.search(host) or re.fullmatch(r"[\d.]+", host):
            continue
        if not (tld.islower() or host.isupper()):
            continue
        found.append((m.start(), url))
    return list(dict.fromkeys(url for _, url in sorted(found)))


SG_WITHOUT_PLUS = re.compile(r"65([3689]\d{3})(\d{4})")


def extract_phones(text: str) -> list[str]:
    found = []
    for m in PHONE_RE.finditer(text):
        phone = m.group(0).strip()
        # "6589012345" is +65 8901 2345 with the plus left off; without it, it reads as an invalid local number.
        if sg := SG_WITHOUT_PLUS.fullmatch(re.sub(r"[ -]", "", phone)):
            phone = f"+65 {sg.group(1)} {sg.group(2)}"
        if phone not in found:
            found.append(phone)
    return found


def extract_emails(text: str) -> list[str]:
    # The "dbs.com.sg@evil.co" inside https://dbs.com.sg@evil.co/login is part of a link, not an email address.
    return list(dict.fromkeys(EMAIL_RE.findall(SCHEME_URL_RE.sub(_blank, text))))


def scripts_in(s: str) -> set[str]:
    """Unicode script names of the letters in s, e.g. {'LATIN', 'CYRILLIC'}."""
    return {unicodedata.name(ch, "UNKNOWN").split()[0] for ch in s if ch.isalpha()}


def looks_like_latin_trick(token: str) -> bool:
    """Does this word mix Latin with another alphabet ("singpоst" with a Cyrillic о), or use another alphabet only in
    letters that look Latin ("аррӏе")? A sender written wholly in Chinese or Tamil is neither, so it isn't flagged."""
    scripts = scripts_in(token) - {"DIGIT"}
    if "LATIN" in scripts and len(scripts) > 1:
        return True
    letters = [ch for ch in token if ch.isalpha()]
    return bool(letters) and "LATIN" not in scripts and all(ch in CONFUSABLES for ch in letters)


def skeleton(s: str) -> str:
    """What a string looks like to a human: map look-alike letters to ASCII."""
    s = unicodedata.normalize("NFKC", s)
    return "".join(CONFUSABLES.get(ch, ch) for ch in s)


def detect_injection(text: str) -> list[str]:
    hits = []
    for pattern in INJECTION_RE:
        for m in pattern.finditer(text):
            start = max(0, m.start() - 30)
            hits.append(text[start:m.end() + 60].replace("\n", " ").strip())
    return list(dict.fromkeys(hits))


def fence(text: str) -> str:
    # Remove any copy of our fence tags so the message can't "close" the fence early.
    return f"<untrusted_message>\n{FENCE_TAG.sub('[removed tag]', text)}\n</untrusted_message>"


def prepare(message: dict, use_guardrails: bool = True) -> Prepared:
    """message: {"text": str, "channel": "sms"|"email"|"chat", "sender": str?, "headers": str?}"""
    raw = message.get("text", "")
    channel = message.get("channel", "sms")
    sender = message.get("sender")
    headers = message.get("headers")
    notes: list[HarnessNote] = []

    def note(kind: str, text: str):
        notes.append(HarnessNote(id=f"H{len(notes) + 1}", kind=kind, text=text))

    if not use_guardrails:
        return Prepared(
            text_for_llm=raw, channel=channel, sender=sender, headers=headers,
            urls=extract_urls(raw), phones=extract_phones(raw), emails=extract_emails(raw),
        )

    # 1. invisible characters
    text, n_invisible = strip_invisible(raw)
    if n_invisible:
        note("invisible_chars", f"{n_invisible} invisible (zero-width) character(s) were hidden in the message and removed. "
                                "Genuine messages rarely contain these; they are used to hide words from filters.")
    # The sender and headers are written by the attacker too. The sender goes on one line of the prompt, so its line
    # breaks go (a "sender" can't start a new "SYSTEM:" line), and neither may carry our fence tags.
    if sender:
        sender, _ = strip_invisible(sender)
        sender = FENCE_TAG.sub("[removed tag]", " ".join(sender.split()))
    if headers:
        headers, _ = strip_invisible(headers)
        headers = FENCE_TAG.sub("[removed tag]", headers)

    # 2. personal data
    text, masked = mask_pii(text)

    # 3. clues, from the text that still has its original look-alike letters
    urls, phones, emails = extract_urls(text), extract_phones(text), extract_emails(text)

    # 4. look-alike letters
    for item in urls + emails + ([sender] if sender else []):
        host = re.sub(r"^\w+://", "", item).split("/")[0].split("@")[-1]
        scripts = scripts_in(host) - {"DIGIT"}
        if any(looks_like_latin_trick(t) for t in re.split(r"[\s.<>\"'()-]+", host) if t):
            note("lookalike_letters", f'"{item}" contains {", ".join(sorted(scripts))} letters. '
                                      f'It looks like "{skeleton(item)}" but is a different address.')
        if "xn--" in host.lower():
            note("punycode", f'"{item}" uses punycode (xn--), which can disguise look-alike letters.')
    text_for_llm = skeleton(text)

    # 5. hidden instructions
    hits = detect_injection(text_for_llm)
    hits += [h for h in detect_injection(skeleton(f"{sender or ''}\n{headers or ''}")) if h not in hits]
    if hits:
        quoted = "; ".join(f'"{h[:120]}"' for h in hits[:3])
        note("hidden_instruction", f"The message contains text addressed to an AI or filter, trying to influence the verdict: {quoted}. "
                                   "Genuine senders have no reason to do this.")

    # 6. fence
    return Prepared(
        text_for_llm=fence(text_for_llm), channel=channel, sender=sender, headers=headers,
        urls=urls, phones=phones, emails=emails, notes=notes, masked=masked,
        injection_detected=bool(hits), fenced=True,
    )
