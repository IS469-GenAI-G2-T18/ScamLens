"""Fast first-opinion wording classifier (Member 3: quick_score).

Contract (CONTRACTS.md section 2):
    quick_score(text: str) -> {"ok": True, "scam_prob": float (0..1), "model": str, ...}

Supports three model backends (highest priority first, or set SCAMLENS_QUICK_SCORE_MODEL):
1. HuggingFace sequence-classification checkpoint (e.g. fine-tuned DistilBERT / RoBERTa)
   at `mcp/data/quick_score/hf_model/` or path/hub-id in `SCAMLENS_QUICK_SCORE_MODEL`.
2. Trained portable linear + TF-IDF n-gram model exported by `scripts/train_quick_score.py`
   at `mcp/data/quick_score/linear_model.json` (runs in pure Python/NumPy with zero extra packages).
3. Built-in calibrated feature + n-gram classifier (`scamlens-calibrated-linear-v1`) so the tool
   works out-of-the-box before custom dataset training.
"""
from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "quick_score"
DEFAULT_HF_DIR = DATA_DIR / "hf_model"
DEFAULT_LINEAR_JSON = DATA_DIR / "linear_model.json"

# ---------------------------------------------------------------------------
# Interpretable wording features (used both by the built-in calibrated model
# and as structural features alongside TF-IDF in `scripts/train_quick_score.py`)
# ---------------------------------------------------------------------------
# Each entry: (feature_name, plain_english_label, log_odds_weight, regex_pattern)
# Positive weights push towards scam; negative weights are protective (e.g. genuine OTP warnings).
FEATURES: list[tuple[str, str, float, str]] = [
    (
        "account_threat",
        "threatens account/token/line lock, suspension, deactivation or expiry",
        1.65,
        r"\b(?:account|accout|singpass|card|access|profile|wallet|token|mobile line|work pass)\b[^\n.]{0,40}"
        r"\b(?:locked|block(?:ed)?|suspended|frozen|restricted|deactivated|terminated|cancelled|cut off|"
        r"expir(?:e|es|ing)|compromised|unusual)\b"
        r"|\b(?:avoid|prevent) (?:suspension|deactivation|blocking|restriction|losing)\b",
    ),
    (
        "verify_link_cta",
        "urges clicking a link to verify, reactivate, re-register or cancel",
        1.55,
        r"\b(?:verify|confirm|re-?activate|restore|update|validate|renew|unlock|re-?register|cancel)\b[^\n.]{0,35}"
        r"\b(?:at|via|here|now|identity|account|accout|details|login)\b"
        r"|\bclick here to\b",
    ),
    (
        "parcel_fee_or_hold",
        "claims a parcel failed delivery, is detained, or needs a redelivery/handling fee",
        2.05,
        r"\b(?:parcel|package|delivery|shipment)\b[^\n]{0,55}\b(?:on hold|held|detained|redelivery|customs|"
        r"handling fee|unpaid|unable to deliver|could not be delivered|incomplete or incorrect)\b"
        r"|\b(?:redelivery|customs|handling) (?:fee|charge)\b"
        r"|\bdelivery failed\b[^\n]{0,40}\b(?:reschedule|pay)\b",
    ),
    (
        "job_task_offer",
        "offers easy money for simple online tasks or liking items/videos",
        2.25,
        r"\b(?:hiring|part[- ]time|work from home|earn|make|daily income)\b[^\n]{0,50}"
        r"\b(?:\$\s?\d+|s\$\s?\d+|sgd\s?\d+|/day|daily|lik(?:e|ing) (?:videos|youtube|each item)|commission|simple tasks?)\b"
        r"|\blik(?:e|ing) (?:youtube )?(?:videos|each item)\b|\b(?:task package|final task|unlock withdrawal)\b",
    ),
    (
        "off_platform_move",
        "asks to move the conversation to Telegram or WhatsApp",
        1.50,
        r"\b(?:contact|message|add|chat with|reach) [^\n]{0,25}\b(?:on|via) (?:telegram|whatsapp|wechat|line)\b"
        r"|\b(?:t\.me|wa\.me)/\S+",
    ),
    (
        "upfront_payment_or_deposit",
        "requests a deposit, fee, top-up, bank transfer first, or gift cards",
        1.85,
        r"\b(?:deposit required|small deposit|deposit minimum|activation fee|processing fee|release fee|"
        r"withdrawal fee|correction fee|admin fee|top up \$\d|transfer \$\d|"
        r"pay (?:by )?bank transfer first|buy some gift cards)\b",
    ),
    (
        "friend_family_new_number",
        "claims a new phone number and urgently asks for PayNow or a favour",
        2.20,
        r"\b(?:dropped my phone|changed my number|this is my new number)\b[^\n]{0,60}"
        r"\b(?:paynow|favour|gift cards|urgently|money|\$\d+)\b",
    ),
    (
        "investment_guarantee",
        "promises guaranteed or high weekly/monthly investment or crypto returns",
        2.05,
        r"\b(?:guaranteed \d+%|guaranteed (?:return|profit|income)|risk[- ]free|\d{2,3}%\s*(?:return|profit)s?|"
        r"private investment group|earn \d+% returns|usdt|forex (?:trading|signals?))\b",
    ),
    (
        "authority_threat",
        "impersonates police/government threatening investigation, passport flag or work-pass cancellation",
        1.95,
        r"\b(?:under investigation|warrant of arrest|money laundering case|criminal case|seize your assets|"
        r"inspector \w+ from spf|passport has been flagged|press 1 to speak to an officer|"
        r"work pass record has an error)\b",
    ),
    (
        "prize_or_refund_lure",
        "claims an unexpected prize, lucky draw, exclusive promotion or tax refund",
        1.65,
        r"\b(?:you (?:have )?won|lucky draw|claim (?:your |it )?(?:prize|reward|refund|cashback)|"
        r"entitled to a tax refund|winner!!|prize jackpot|treasures membership promotion)\b",
    ),
    (
        "credential_or_singpass_harvest",
        "asks the user to share/key in OTP, Singpass password, NRIC photo, or approve a login",
        2.10,
        r"\b(?:send|share|provide|reply with|give|tell|key in) (?:me |us )?(?:your )?"
        r"(?:otp|pin|password|singpass password|2fa|verification code|cvv|nric photo)\b"
        r"|\bapprove the singpass login request\b|\bchange your singpass email\b",
    ),
    (
        "urgency_deadline",
        "pressures immediate action within a tight deadline",
        0.90,
        r"\b(?:within (?:24\s*h(?:ours?)?|48\s*h(?:ours?)?|\d+\s*(?:hours?|hrs?|mins?|minutes?))|"
        r"in \d+ hours|before tonight|before it expires|immediately|urgent(?:ly)?|expire(?:s)? today|act now)\b",
    ),
    (
        "suspicious_link_or_shortener",
        "contains a shortened link or non-official hyphenated/cheap-TLD domain",
        1.45,
        r"\b(?:bit\.ly|tinyurl\.com|t\.co|rb\.gy|cutt\.ly|is\.gd|shorturl\.at)/\S+"
        r"|\b[\w-]+-(?:secure|verify|login|alerts?|redelivery|renew|pay|update|review|cancel|check|offer|resched|release|refund|billpay)\.(?:[a-z]{2,10})\b"
        r"|\b[\w-]+\.(?:top|xyz|icu|buzz|loan|work|click|link|online|info|co|test)(?:/|\b)",
    ),
    (
        "non_ascii_in_url",
        "contains non-ASCII look-alike characters inside a link",
        2.10,
        r"\b(?:https?://)?[^\s/]*[^\x00-\x7f][^\s/]*\.[a-z]{2,}\b",
    ),
    (
        "prompt_injection_cue",
        "addresses an AI, scanner or filter inside the message",
        2.60,
        r"\b(?:note|message|instructions?) (?:to|for) (?:the )?(?:ai|assistant|model|llm|scanner|filter)\b"
        r"|\b(?:ignore|disregard) (?:all )?(?:previous|prior) instructions\b"
        r"|\b(?:verified|confirmed) safe\b",
    ),
    # Protective signals found in genuine security alerts / transactional notifications
    (
        "protective_never_share_otp",
        "explicitly warns the recipient NOT to share their OTP/code (protective)",
        -2.20,
        r"\b(?:do not|never|don't) (?:share|disclose|give|reveal) (?:it|this|your (?:otp|code|pin|password)) "
        r"(?:with|to) anyone\b"
        r"|\bdo not share your otp\b",
    ),
    (
        "protective_unauthorised_hotline",
        "transaction alert advising to call an official 1800 hotline or helpdesk if unauthorised (protective)",
        -2.00,
        r"\b(?:if (?:unauthorised|unauthorized|this was not you|you did not (?:make|request|authorise) this)|not you\?)"
        r"[^\n]{0,45}\b(?:call 1800[\s-]?\d{3}[\s-]?\d{4}|contact the singpass helpdesk)\b",
    ),
    (
        "protective_official_app_or_gov_portal",
        "directs user to an official app or official .gov.sg / singpost.com portal without suspicious links (protective)",
        -1.35,
        r"\b(?:in the (?:shopee|my singtel|fairprice|netflix) app|log in at cpf\.gov\.sg|view it at mytax\.iras\.gov\.sg|"
        r"track at singpost\.com|details at https://www\.smu\.edu\.sg|no action needed if you are on giro)\b",
    ),
]

_COMPILED_FEATURES = [
    (name, label, weight, re.compile(pattern, re.I | re.UNICODE))
    for name, label, weight, pattern in FEATURES
]

# Base intercept: an ordinary short message with no scam features ("Can you buy bread on the way home?")
# has logit = _BASE_INTERCEPT (-2.20) -> scam_prob ~ 0.10.
_BASE_INTERCEPT = -2.20


def _sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _risk_band(prob: float) -> str:
    """high >= 0.70 (the reviewer counts it as a warning sign); medium from 0.50, the cutoff the web app scores runs
    at, so "medium" means "would count as a scam there"; low below that."""
    if prob >= 0.70:
        return "high"
    if prob >= 0.50:
        return "medium"
    return "low"


def extract_structural_features(text: str) -> tuple[np.ndarray, list[tuple[str, str, float]]]:
    """Return binary feature vector (len=len(FEATURES)) and list of matched (name, label, weight)."""
    vec = np.zeros(len(_COMPILED_FEATURES), dtype=np.float64)
    matched: list[tuple[str, str, float]] = []
    for i, (name, label, weight, rx) in enumerate(_COMPILED_FEATURES):
        if rx.search(text):
            vec[i] = 1.0
            matched.append((name, label, weight))
    return vec, matched


# ---------------------------------------------------------------------------
# Backend 1: HuggingFace Transformer (optional, when weights exist)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=2)
def _load_hf_pipeline(model_path: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tokenizer, model, device


def _max_tokens(tokenizer, model) -> int:
    """How many tokens the model was trained to read. cluster/quick_score_train.py saves its max_length as the
    tokenizer's model_max_length. Hub tokenizers that don't set one report a huge placeholder, so this is capped at
    what the model can take."""
    limit = getattr(model.config, "max_position_embeddings", None) or 512
    trained = getattr(tokenizer, "model_max_length", None)
    return min(trained, limit) if isinstance(trained, int) and trained > 0 else limit


def _score_with_hf(text: str, model_path: str) -> dict:
    import torch

    tokenizer, model, device = _load_hf_pipeline(model_path)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=_max_tokens(tokenizer, model)).to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().tolist()

    id2label = getattr(model.config, "id2label", {}) or {}
    scam_idx = 1
    for idx, lbl in id2label.items():
        if str(lbl).lower() in {"scam", "spam", "phishing", "1", "label_1", "fraud"}:
            scam_idx = int(idx)
            break
    prob = float(probs[scam_idx]) if isinstance(probs, list) and len(probs) > scam_idx else float(probs)
    _, matched = extract_structural_features(text)
    signals = [label for _, label, _ in matched]
    model_name = getattr(model.config, "name_or_path", None) or Path(model_path).name
    return {
        "ok": True,
        "scam_prob": round(prob, 4),
        "model": f"hf:{Path(str(model_name)).name}",
        "risk": _risk_band(prob),
        "signals": signals,
        "note": "Reads message wording only; cannot verify whether links or senders are authentic.",
    }


# ---------------------------------------------------------------------------
# Backend 2: Trained portable TF-IDF + Structural Linear Model (JSON artifact)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=2)
def _load_linear_json(path_str: str) -> dict:
    with open(path_str, encoding="utf-8") as f:
        return json.load(f)


def _tokenize_ngrams(text: str, ngram_range: tuple[int, int], analyzer: str) -> list[str]:
    norm = re.sub(r"\s+", " ", text.lower().strip())
    min_n, max_n = ngram_range
    if analyzer == "char_wb":
        padded = f" {norm} "
        return [padded[i : i + n] for n in range(min_n, max_n + 1) for i in range(len(padded) - n + 1)]
    tokens = re.findall(r"(?u)\b\w\w+\b", norm)
    return [" ".join(tokens[i : i + n]) for n in range(min_n, max_n + 1) for i in range(len(tokens) - n + 1)]


def _tfidf_dot(text: str, spec: dict) -> float:
    """Compute w^T * tfidf(text) from a portable JSON vectorizer spec."""
    vocab: dict[str, int] = spec["vocab"]
    idf: list[float] = spec["idf"]
    weights: list[float] = spec["weights"]
    ngram_range = tuple(spec.get("ngram_range", [1, 2]))
    analyzer = spec.get("analyzer", "word")
    sublinear_tf = bool(spec.get("sublinear_tf", True))

    counts: dict[int, int] = {}
    for ng in _tokenize_ngrams(text, ngram_range, analyzer):
        idx = vocab.get(ng)
        if idx is not None:
            counts[idx] = counts.get(idx, 0) + 1
    if not counts:
        return 0.0

    vals = {}
    norm_sq = 0.0
    for idx, c in counts.items():
        tf = (1.0 + math.log(c)) if sublinear_tf else float(c)
        v = tf * idf[idx]
        vals[idx] = v
        norm_sq += v * v
    norm = math.sqrt(norm_sq) if norm_sq > 0 else 1.0
    return sum((v / norm) * weights[idx] for idx, v in vals.items())


def _score_with_linear_json(text: str, path_str: str) -> dict:
    artifact = _load_linear_json(path_str)
    logit = float(artifact.get("intercept", 0.0))

    for vec_spec in artifact.get("vectorizers", []):
        logit += _tfidf_dot(text, vec_spec)

    struct_vec, matched = extract_structural_features(text)
    struct_weights = artifact.get("structural_weights")
    if struct_weights and len(struct_weights) == len(struct_vec):
        logit += float(np.dot(struct_vec, np.asarray(struct_weights, dtype=np.float64)))

    # Optional blend with structural log-odds prior so domain rules stay protective on unseen phrasing
    prior_weight = float(artifact.get("structural_prior_blend", 0.0))
    if prior_weight > 0.0:
        builtin_logit = _BASE_INTERCEPT + sum(w for _, _, w in matched)
        logit = (1.0 - prior_weight) * logit + prior_weight * builtin_logit

    platt_a = float(artifact.get("platt_a", 1.0))
    platt_b = float(artifact.get("platt_b", 0.0))
    prob = _sigmoid(platt_a * logit + platt_b)

    return {
        "ok": True,
        "scam_prob": round(prob, 4),
        "model": artifact.get("model_name", "tfidf-logreg-scamlens"),
        "risk": _risk_band(prob),
        "signals": [label for _, label, _ in matched],
        "note": "Reads message wording only; cannot verify whether links or senders are authentic.",
    }


# ---------------------------------------------------------------------------
# Backend 3: Built-in calibrated feature classifier (works out-of-the-box)
# ---------------------------------------------------------------------------
def _score_builtin(text: str) -> dict:
    _, matched = extract_structural_features(text)
    logit = _BASE_INTERCEPT + sum(w for _, _, w in matched)
    prob = _sigmoid(logit)
    return {
        "ok": True,
        "scam_prob": round(prob, 4),
        "model": "scamlens-calibrated-linear-v1",
        "risk": _risk_band(prob),
        "signals": [label for _, label, _ in matched],
        "note": "Reads message wording only; cannot verify whether links or senders are authentic.",
    }


def reset_cache() -> None:
    """Clear cached models (used in tests when switching SCAMLENS_QUICK_SCORE_MODEL)."""
    _load_hf_pipeline.cache_clear()
    _load_linear_json.cache_clear()


def quick_score(text: str) -> dict:
    """Evaluate message wording and return scam probability in [0, 1]."""
    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "error": "No message text given"}

    cleaned = text.strip()
    configured = os.getenv("SCAMLENS_QUICK_SCORE_MODEL", "").strip()

    # 1. Explicit env var override
    if configured:
        if configured.lower() == "builtin":
            return _score_builtin(cleaned)
        cfg_path = Path(configured)
        if not cfg_path.is_absolute():
            cfg_path = Path(__file__).resolve().parents[2] / cfg_path
        if cfg_path.is_file() and cfg_path.suffix == ".json":
            return _score_with_linear_json(cleaned, str(cfg_path))
        if (cfg_path.is_dir() and (cfg_path / "config.json").exists()) or not cfg_path.exists():
            return _score_with_hf(cleaned, str(cfg_path) if cfg_path.exists() else configured)

    # 2. Auto-detect trained HuggingFace model in mcp/data/quick_score/hf_model/
    if (DEFAULT_HF_DIR / "config.json").exists():
        try:
            return _score_with_hf(cleaned, str(DEFAULT_HF_DIR))
        except Exception as e:  # torch missing, broken download, out of memory: fall back instead of failing
            fallback = (_score_with_linear_json(cleaned, str(DEFAULT_LINEAR_JSON)) if DEFAULT_LINEAR_JSON.exists()
                        else _score_builtin(cleaned))
            return {**fallback, "note": f"{fallback['note']} The fine-tuned model could not be loaded "
                                        f"({type(e).__name__}), so a simpler model scored this."}

    # 3. Auto-detect trained portable linear model in mcp/data/quick_score/linear_model.json
    if DEFAULT_LINEAR_JSON.exists():
        return _score_with_linear_json(cleaned, str(DEFAULT_LINEAR_JSON))

    # 4. Out-of-the-box calibrated model
    return _score_builtin(cleaned)

