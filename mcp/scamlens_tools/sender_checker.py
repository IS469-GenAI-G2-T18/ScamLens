"""Sender checker: is this number or SMS sender name a real contact of the organisation it claims to be?"""
from __future__ import annotations

import re

import phonenumbers
from phonenumbers import NumberParseException, PhoneNumberType, number_type

from .reference import find_brands_in_text, official_contacts, official_owner_of_domain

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


# Since 31 Jan 2023, Singapore networks show SMS from unregistered sender names as "Likely-SCAM".
LIKELY_SCAM_LABEL = "likely-scam"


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
        if claimed and owner != claimed:
            flags.append(f"sender name belongs to {owner}, not {claimed}")
            risk = "medium"
        else:
            risk = "low"
    else:
        # Not on our list. The list is incomplete, so that alone is a gap, not a warning sign.
        # It is a warning sign when the name uses an organisation whose real sender names we know.
        named = sorted(find_brands_in_text(sender) | ({claimed} if claimed else set()))
        known = {org: ids for org in named if (ids := _official_for(org, "sms_sender_id"))}
        if known:
            for org, ids in known.items():
                flags.append(f"not one of {org}'s sender names on our list ({', '.join(ids)})")
            risk = "medium"
        else:
            could_not_check.append("whether this sender name is registered: it is not on our list, "
                                   "which covers only some organisations")
            risk = "unknown"

    result.update(flags=flags, risk=risk, could_not_check=could_not_check,
                  official_contacts_for_claimed_org=_official_for(claimed, "phone") if claimed else [])
    return result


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
        result.update(kind="phone", valid=False, flags=["not a valid phone number"], risk="medium")
        return result

    e164 = phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)
    region = phonenumbers.region_code_for_number(num)
    ntype = _TYPE_NAMES.get(number_type(num), "unknown type")
    owner = _match("phone", e164)
    valid = phonenumbers.is_valid_number(num)

    if not valid:
        flags.append("number is not a valid, assignable number")
    if region and region != "SG":
        flags.append(f"overseas number (from {region})")
    if claimed and owner != claimed:
        flags.append(f"not an official {claimed} number on our list")
        if ntype == "mobile":
            flags.append("organisations normally contact you from hotlines, not personal mobiles")
    if owner and claimed and owner != claimed:
        flags.append(f"this number belongs to {owner}")

    if owner and (not claimed or owner == claimed):
        risk = "low"
    elif claimed and owner != claimed:
        risk = "high" if ntype == "mobile" or (region and region != "SG") else "medium"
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
        official_contacts_for_claimed_org=_official_for(claimed, "phone") if claimed else [],
        flags=flags,
        risk=risk,
    )
    return result
