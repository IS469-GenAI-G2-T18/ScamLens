"""Tests for Member 3's quick_score classifier tool and training pipeline."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from scamlens_tools.quick_score import DEFAULT_LINEAR_JSON, quick_score, reset_cache

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_MESSAGES = ROOT / "data" / "sample_messages.jsonl"
SG_MESSAGES = ROOT / "mcp" / "data" / "training" / "sources" / "sg_messages.csv"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    # Pin the model these tests were written for: the tracked TF-IDF model, not whichever BERT model this laptop has
    # made live in mcp/data/quick_score/hf_model/ (the README's setup step 3 downloads one).
    if DEFAULT_LINEAR_JSON.exists():
        monkeypatch.setenv("SCAMLENS_QUICK_SCORE_MODEL", str(DEFAULT_LINEAR_JSON))
    else:
        monkeypatch.setenv("SCAMLENS_QUICK_SCORE_MODEL", "builtin")
    reset_cache()
    yield
    reset_cache()


def test_quick_score_contract_fields():
    res = quick_score("DBS: Your account is locked. Verify at dbs-secure.co within 24h.")
    assert res["ok"] is True
    assert isinstance(res["scam_prob"], float)
    assert 0.0 <= res["scam_prob"] <= 1.0
    assert isinstance(res["model"], str) and res["model"]
    assert res["risk"] in {"high", "medium", "low"}
    assert isinstance(res["signals"], list)


def test_empty_text_returns_ok_false():
    assert quick_score("") == {"ok": False, "error": "No message text given"}
    assert quick_score("   \n\t ") == {"ok": False, "error": "No message text given"}


def test_separates_sample_scams_and_genuine_messages():
    with open(SAMPLE_MESSAGES, encoding="utf-8") as f:
        samples = [json.loads(line) for line in f if line.strip()]

    scam_probs = []
    genuine_probs = []
    for s in samples:
        res = quick_score(s["text"])
        assert res["ok"] is True
        if s["label"] == "scam":
            scam_probs.append((s["id"], res["scam_prob"]))
            assert res["scam_prob"] >= 0.65, f"Expected high scam_prob for {s['id']}, got {res}"
        else:
            genuine_probs.append((s["id"], res["scam_prob"]))
            assert res["scam_prob"] <= 0.35, f"Expected low scam_prob for {s['id']}, got {res}"

    assert min(p for _, p in scam_probs) > max(p for _, p in genuine_probs)


def test_sg_messages_dataset_accuracy():
    if not SG_MESSAGES.exists():
        pytest.skip("sg_messages.csv not present")
    with open(SG_MESSAGES, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    correct = 0
    for r in rows:
        prob = quick_score(r["text"])["scam_prob"]
        pred = "scam" if prob >= 0.5 else "genuine"
        if pred == r["label"]:
            correct += 1
    assert correct / len(rows) >= 0.92


def test_genuine_bank_otp_and_transaction_alerts_not_flagged_as_scam():
    # Genuine bank alerts contain words like "OTP", "unauthorised", or "URGENT",
    # so quick_score must recognise protective patterns rather than naive keyword counting.
    otp_msg = "Your DBS OTP is 482913. Do not share it with anyone. If you did not request this, call 1800 111 1111."
    tx_msg = "DBS: A transaction of SGD 1,250.00 was made on your card ending 1234. If unauthorised, call 1800 111 1111."
    assert quick_score(otp_msg)["scam_prob"] < 0.25
    assert quick_score(tx_msg)["scam_prob"] < 0.25


def test_trained_portable_linear_model_roundtrip(tmp_path, monkeypatch):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from scripts.train_quick_score import load_dataset, train_linear

    texts, labels = load_dataset(SAMPLE_MESSAGES)
    all_texts = texts * 4
    all_labels = np.tile(labels, 4)

    out_json = tmp_path / "linear_model.json"
    metrics = train_linear(all_texts, all_labels, out_json, val_ratio=0.25, seed=7)
    assert out_json.exists()
    assert metrics["f1"] >= 0.85

    monkeypatch.setenv("SCAMLENS_QUICK_SCORE_MODEL", str(out_json))
    reset_cache()

    scam_res = quick_score("DBS: Your account is locked. Verify at dbs-secure.co within 24h.")
    gen_res = quick_score("Can you buy bread on the way home? Thanks!")
    assert scam_res["ok"] is True
    assert scam_res["model"] == "tfidf-logreg-scamlens"
    assert scam_res["scam_prob"] > gen_res["scam_prob"]


def test_default_trained_artifact_exists_if_built():
    if DEFAULT_LINEAR_JSON.exists():
        res = quick_score("DBS: Your account is locked. Verify at dbs-secure.co within 24h.")
        assert res["model"] == "tfidf-logreg-scamlens"



def test_hf_model_reads_messages_at_its_trained_length():
    from types import SimpleNamespace as NS

    from scamlens_tools.quick_score import _max_tokens

    bert = NS(config=NS(max_position_embeddings=512))
    assert _max_tokens(NS(model_max_length=192), bert) == 192     # saved by cluster/quick_score_train.py
    assert _max_tokens(NS(model_max_length=int(1e30)), bert) == 512  # hub placeholder for "not set"
    assert _max_tokens(NS(), NS(config=NS())) == 512
