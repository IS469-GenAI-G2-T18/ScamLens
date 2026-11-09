"""Sender checker: is this number or SMS sender name a real contact of the organisation it claims to be?"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

import phonenumbers
from phonenumbers import NumberParseException, PhoneNumberType, number_type

from .reference import GOVERNMENT, find_brands_in_text, is_government, official_contacts, official_owner_of_domain

_TYPE_NAMES = {
    PhoneNumberType.MOBILE: "mobile",
    PhoneNumberType.FIXED_LINE: "landline",
    PhoneNumberType.FIXED_LINE_OR_MOBILE: "landline or mobile",
    PhoneNumberType.TOLL_FREE: "toll-free hotline",
    PhoneNumberType.PREMIUM_RATE: "premium rate",
    PhoneNumberType.VOIP: "internet (VoIP) number",
    PhoneNumberType.SHARED_COST: "shared cost",
    PhoneNumberType.UAN: "company hotline",
}


def _e164(raw: str) -> str | None:
    try:
        num = phonenumbers.parse(raw, "SG")
    except NumberParseException:
        return None
    return phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)


def _official_for(org: str | None, kind: str) -> list[str]:
    return [c.value for c in official_contacts() if c.kind == kind and (org is None or c.org == org)]


def _match(kind: str, value: str) -> str | None:
    """The organisation that officially uses `value`, if any."""
    for c in official_contacts():
        if c.kind != kind:
            continue
        if kind == "phone" and _e164(c.value) == value:
            return c.org
        if kind == "sms_sender_id" and _id_key(c.value) == _id_key(value):
            return c.org
    return None


def _id_key(sender_id: str) -> str:
    """Sender names compared ignoring case and spaces: 'Ninja Van' and 'NinjaVan' are the same."""
    return re.sub(r"\s+", "", sender_id).lower()


# Lines that answer for the police and for scam reports alike: a police message may give ScamShield's 1799.
SAFETY_LINES = {"SPF", "ScamShield"}


def same_org(owner: str | None, claimed: str | None) -> bool:
    """Does a contact owned by `owner` fit a message from `claimed`? Only two groupings beyond an exact match:
    the shared gov.sg sender name fits any government body, and 1799/999 fit both the police and ScamShield.
    Every other contact must belong to the organisation itself, so a CPF number in an IRAS message still fails."""
    if not claimed or owner == claimed:
        return True
    if owner == GOVERNMENT and is_government(claimed):
        return True
    return owner in SAFETY_LINES and claimed in SAFETY_LINES


# Since 31 Jan 2023, Singapore networks show SMS from unregistered sender names as "Likely-SCAM".
LIKELY_SCAM_LABEL = "likely-scam"


def _alnum(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def imitated_sender_ids(sender: str) -> dict[str, str]:
    """Official sender names this unlisted name copies, as {official name: org}: the same letters with other
    punctuation (gov-sg), the name plus extra text (DBS-Alert, SG-DBS), its words reordered (SG-GOV), or a
    near spelling (SG-Post). A different name that merely belongs to a brand, like POSB, copies nothing."""
    key, words = _alnum(sender), set(re.findall(r"[a-z0-9]+", sender.lower()))
    found = {}
    for c in official_contacts():
        if c.kind != "sms_sender_id":
            continue
        official, official_words = _alnum(c.value), set(re.findall(r"[a-z0-9]+", c.value.lower()))
        if (key == official
                or (len(official) >= 3 and official in key)
                or (len(official_words) > 1 and official_words <= words)
                or (len(official) >= 4 and SequenceMatcher(None, key, official).ratio() >= 0.8)):
            found[c.value] = c.org
    return found


def _check_sender_id(sender: str, claimed: str | None, result: dict) -> dict:
    owner = _match("sms_sender_id", sender)
    result.update(kind="sms_sender_id", official_owner=owner)
    flags: list[str] = []
    could_not_check: list[str] = []

    if _id_key(sender) == LIKELY_SCAM_LABEL:
        flags.append("the phone labelled this sender 'Likely-SCAM', which Singapore networks do for "
                     "sender names that are not registered")
        risk = "high"
    elif owner:
        if not same_org(owner, claimed):
            flags.append(f"sender name belongs to {owner}, not {claimed}")
            risk = "medium"
        else:
            risk = "low"
    elif copied := imitated_sender_ids(sender):
        # Not on our list, but built from a real sender name: the usual way to fake one.
        for official, org in copied.items():
            flags.append(f"looks like {org}'s sender name '{official}' but is not it")
        risk = "medium"
    else:
        # Not on our list. The list is incomplete, so that alone is a gap, not a warning sign.
        could_not_check.append("whether this sender name is registered: it is not on our list, "
                               "which covers only some organisations")
        risk = "unknown"

    result.update(flags=flags, risk=risk, could_not_check=could_not_check,
                  official_contacts_for_claimed_org=_official_for(claimed, "phone") if claimed else [])
    return result


NOT_A_PHONE = "not a valid phone number (it may be a code, order or reference number)"


def looks_like_phone(sender: str) -> bool:
    return bool(re.fullmatch(r"[+\d\s()\-]{3,}", sender.strip()))


def check_sender(sender: str, claimed_org: str = "") -> dict:
    """Check a phone number or SMS sender name. `claimed_org` is who the message says it is from, e.g. 'DBS'."""
    sender = sender.strip()
    claimed = None
    if claimed_org:
        # The agent may name the organisation by a sender name or domain ("gov.sg"), not by its name.
        found = find_brands_in_text(claimed_org)
        claimed = next(iter(found)) if found else (
            _match("sms_sender_id", claimed_org) or official_owner_of_domain(claimed_org.strip()) or claimed_org)
    flags: list[str] = []
    result: dict = {"sender": sender, "claimed_org": claimed}

    if not looks_like_phone(sender):
        return _check_sender_id(sender, claimed, result)

    try:
        num = phonenumbers.parse(sender, "SG")
    except NumberParseException:
        num = None
    e164 = phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164) if num else None
    owner = _match("phone", e164) if e164 else None
    official_for_claimed = _official_for(claimed, "phone") if claimed else []

    valid = num is not None and phonenumbers.is_valid_number(num)
    if not owner and not valid and (num is None or not sender.startswith("+")):
        # Order numbers, reference numbers and codes look like phone numbers to the harness. A number nobody can
        # call says nothing about the sender either way. A number written with a + country code is meant to be
        # dialled, so it is checked as a phone even when it is not a real one (fake numbers are common in scams).
        result.update(kind="phone", e164=e164, valid=False, official_owner=None,
                      official_contacts_for_claimed_org=official_for_claimed,
                      flags=[NOT_A_PHONE], risk="unknown",
                      could_not_check=["who this number belongs to: it is not a valid phone number"])
        return result

    # An invalid number has no region of its own; its country code still says where it is from.
    region = phonenumbers.region_code_for_number(num) or phonenumbers.region_code_for_country_code(num.country_code)
    region = None if region in ("ZZ", "001") else region
    ntype = _TYPE_NAMES.get(number_type(num), "unknown type")
    overseas = bool(region) and region != "SG"
    could_not_check: list[str] = []

    if not valid and not owner:
        flags.append("number is not a valid, assignable number")
    if overseas:
        flags.append(f"overseas number (from {region})")

    if owner and same_org(owner, claimed):
        risk = "low"
    elif owner:
        flags.append(f"this number belongs to {owner}, not {claimed}")
        risk = "medium"
    elif claimed and (ntype == "mobile" or overseas):
        flags.append(f"not an official {claimed} number on our list")
        if ntype == "mobile":
            flags.append("organisations normally contact you from hotlines, not personal mobiles")
        risk = "high"
    elif claimed and valid:
        # A Singapore landline or hotline not on our list. The list holds only some organisations' numbers,
        # so that is a gap, not a warning sign.
        could_not_check.append(f"whether this number belongs to {claimed}: it is not on our list, "
                               "which holds only some organisations' numbers")
        risk = "unknown"
    elif flags:
        risk = "medium"
    else:
        risk = "unknown"  # an ordinary number with no claim to check against

    result.update(
        kind="phone",
        e164=e164,
        valid=valid,
        country=region,
        number_type=ntype,
        official_owner=owner,
        official_contacts_for_claimed_org=official_for_claimed,
        flags=flags,
        risk=risk,
        could_not_check=could_not_check,
    )
    return result
