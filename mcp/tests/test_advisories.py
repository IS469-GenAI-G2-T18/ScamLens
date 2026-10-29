"""search_advisories runs offline here with keyword search. The meaning-based (embedding) and
hybrid searches are tested only when sentence-transformers and its model are available."""
import csv
import importlib.util

import pytest

import eval_advisories
from scamlens_tools import advisories
from scamlens_tools.advisories import DATA, search_advisories


@pytest.fixture
def keyword(monkeypatch):
    monkeypatch.setenv("SCAMLENS_ADVISORY_SEARCH", "keyword")


@pytest.mark.parametrize("query,scam_type", [
    ("parcel delivery failed click link to redeliver", "parcel_phishing"),
    ("part-time job like products Shopee top up task package", "job_scam"),
    ("caller says my number used for crime, police officer asks me to hand over cash", "government_impersonation"),
    ("crypto trading platform profits cannot withdraw", "investment_scam"),
    ("WhatsApp sent me an APK file to install for payment", "malware_scam"),
    ("guess who I am, unknown number asks for urgent money", "impersonation_friend_family"),
])
def test_finds_the_right_advisory(keyword, query, scam_type):
    r = search_advisories(query)
    assert r["ok"] and r["method"] == "keyword"
    assert r["results"][0]["scam_type"] == scam_type


def test_example_test_case_from_the_readme(keyword):
    """A message-like query matches one of the advisory's example messages, and the result
    carries the official advice the agent can quote in next_steps."""
    r = search_advisories("To start the task package please transfer $150 first")
    top = r["results"][0]
    assert top["title"] == "Fake online job scams impersonating Shopee"
    assert top["matched_on"].startswith("example:")
    assert "does not require pre-payment" in top["advice"]
    assert r["match"] in ("strong", "weak")


def test_result_shape_matches_the_contract(keyword):
    r = search_advisories("bank account unusual login link", k=2)
    assert len(r["results"]) == 2
    for hit in r["results"]:
        assert {"title", "snippet", "source", "score", "advice", "matched_on"} <= set(hit)
        assert 0.0 <= hit["score"] <= 1.0


def test_unrelated_query_is_no_match_and_not_called_safe(keyword):
    r = search_advisories("recipe for chicken rice")
    assert r["match"] == "none"
    assert "does not mean the message is safe" in r["what_the_match_means"]


def test_genuine_bank_alert_is_not_a_strong_match(keyword):
    """A real "new payee" alert is about the same topic as bank phishing, but reads like the
    genuine example, so it must not come back as strong evidence of a scam."""
    r = search_advisories("DBS: A new payee JOHN TAN was added to your account on 12 Oct. Not you? Call 1800 111 1111")
    assert r["match"] != "strong"
    assert "closer_to_genuine" in r["results"][0] and "warning" in r


def test_scam_version_of_the_same_alert_stays_strong(keyword):
    r = search_advisories("OCBC: A new payee has been added to your account. If this was not you, cancel here")
    assert r["match"] == "strong" and "warning" not in r


def test_warm_up_is_skipped_in_keyword_mode(keyword):
    assert advisories.warm_up() is False


def test_empty_query_is_an_error():
    assert search_advisories("  ")["ok"] is False


@pytest.mark.parametrize("method", ["hybrid", "embedding"])
def test_falls_back_to_keyword_when_embeddings_fail(monkeypatch, method):
    monkeypatch.setenv("SCAMLENS_ADVISORY_SEARCH", method)

    def boom(*a, **kw):
        raise ImportError("no sentence_transformers")

    monkeypatch.setattr(advisories, "embedding_scores", boom)
    r = search_advisories("parcel redelivery")
    assert r["ok"] and r["method"] == "keyword" and "note" in r


def test_hybrid_merges_both_rankings(monkeypatch):
    """With a fake meaning scorer that prefers advisory 0, hybrid still respects the keyword ranking."""
    monkeypatch.setenv("SCAMLENS_ADVISORY_SEARCH", "hybrid")
    texts, owner, _ = advisories._passages(advisories._path())
    monkeypatch.setattr(advisories, "embedding_scores",
                        lambda q, p: [0.9 if owner[i] == 0 else 0.1 for i in range(len(texts))])
    r = search_advisories("SingPost WhatsApp parcel address incomplete redelivery", k=3)
    assert r["method"] == "hybrid"
    types = [h["scam_type"] for h in r["results"]]
    assert "parcel_phishing" in types and "job_scam" in types


def test_every_advisory_is_complete():
    with open(DATA, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            assert row["title"] and row["text"] and row["advice"] and row["examples"] and row["scam_type"]
            assert row["advice_origin"] in ("source", "general", "partly")
            assert row["source"].startswith("https://")


def test_eval_keyword_baseline_does_not_regress(monkeypatch):
    monkeypatch.setenv("SCAMLENS_ADVISORY_SEARCH", "keyword")  # restored after the test
    r = eval_advisories.run("keyword")
    assert r["hit@1"] >= 0.9 and r["hit@3"] == 1.0
    assert r["false_strong"] <= 0.25


@pytest.mark.skipif(importlib.util.find_spec("sentence_transformers") is None,
                    reason="sentence-transformers not installed")
def test_embedding_search_matches_by_meaning(monkeypatch):
    monkeypatch.setenv("SCAMLENS_ADVISORY_SEARCH", "embedding")
    r = search_advisories("my package is stuck and they want a small fee to release it")
    if r["method"] != "embedding":
        pytest.skip("embedding model could not be downloaded")
    assert r["results"][0]["scam_type"] == "parcel_phishing"
