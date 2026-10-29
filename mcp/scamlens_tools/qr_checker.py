"""QR code checker: read every QR code in an image, then check what it points to.

Links go through the link checker. Singapore payment QR codes (SGQR / PayNow)
are unpacked so the agent can see who the money would actually go to.
"""
from __future__ import annotations

import base64
import binascii
from pathlib import Path

import cv2
import numpy as np

from .link_checker import check_links, extract_urls


def _load(image: str) -> np.ndarray | None:
    """`image` is a file path or base64-encoded image bytes."""
    path = Path(image)
    if len(image) < 1024 and path.exists():
        data = path.read_bytes()
    else:
        try:
            data = base64.b64decode(image.split(",", 1)[-1], validate=False)
        except (binascii.Error, ValueError):
            return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def decode(img: np.ndarray) -> list[str]:
    detector = cv2.QRCodeDetector()
    ok, texts, _, _ = detector.detectAndDecodeMulti(img)
    found = [t for t in texts if t] if ok else []
    if not found:  # the multi-code detector misses some single codes
        text, _, _ = detector.detectAndDecode(img)
        found = [text] if text else []
    return found


def _tlv(payload: str) -> dict[str, str]:
    """Split an EMV QR payload into {tag: value}."""
    out, i = {}, 0
    while i + 4 <= len(payload):
        tag, length = payload[i:i + 2], payload[i + 2:i + 4]
        if not length.isdigit():
            break
        n = int(length)
        out[tag] = payload[i + 4:i + 4 + n]
        i += 4 + n
    return out


def parse_payment(payload: str) -> dict | None:
    """Unpack an SGQR/PayNow payment code, or None if it isn't one."""
    if not payload.startswith("000201"):
        return None
    fields = _tlv(payload)
    info = {"merchant_name": fields.get("59"), "city": fields.get("60"),
            "amount": fields.get("54"), "paynow_to": None, "editable_amount": None}
    for tag in (f"{n:02d}" for n in range(26, 52)):
        sub = _tlv(fields.get(tag, ""))
        if sub.get("00", "").upper() == "SG.PAYNOW":
            info["paynow_to"] = sub.get("02")
            info["editable_amount"] = sub.get("03") == "1"
    return info


def check_qr(image: str) -> dict:
    img = _load(image)
    if img is None:
        return {"codes_found": 0, "error": "could not read the image", "risk": "unknown"}
    codes = []
    for payload in decode(img):
        entry: dict = {"content": payload}
        payment = parse_payment(payload)
        if payment:
            entry["type"] = "payment"
            entry["payment"] = payment
            entry["flags"] = ["payment QR: confirm the recipient name before paying"]
            entry["risk"] = "medium"
        elif extract_urls(payload):
            entry["type"] = "link"
            entry["link_check"] = check_links(payload)
            entry["risk"] = entry["link_check"]["overall_risk"]
        else:
            entry["type"] = "text"
            entry["risk"] = "unknown"
        codes.append(entry)

    order = {"high": 3, "medium": 2, "unknown": 1, "low": 0}
    worst = max((c["risk"] for c in codes), key=order.get, default="unknown")
    return {"codes_found": len(codes), "overall_risk": worst, "codes": codes}
