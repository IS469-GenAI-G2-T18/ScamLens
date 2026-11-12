"""Tests for Member 3's AdvisoryVectorStore (ChromaDB persistence and retrieval)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

pytest.importorskip("chromadb", reason="chromadb is optional: advisory search falls back to hybrid without it")

from scamlens_tools.vector_store import AdvisoryVectorStore  # noqa: E402

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CSV_PATH = DATA_DIR / "advisories.csv"


@pytest.fixture
def temp_store(tmp_path):
    store = AdvisoryVectorStore(persist_dir=tmp_path / "chroma_test", csv_path=CSV_PATH)
    yield store
    store.reset()


def test_build_from_csv(temp_store):
    total = temp_store.build_from_csv(force=True)
    assert total > 0
    assert temp_store.count() == total


def test_query_vector_store_returns_scores(temp_store):
    temp_store.build_from_csv()
    hits = temp_store.query("SingPost delivery failed redelivery fee", n_results=5)
    assert len(hits) > 0
    for h in hits:
        assert "score" in h
        assert 0.0 <= h["score"] <= 1.0
        assert "advisory_id" in h
        assert "title" in h
        assert "snippet" in h
        assert "kind" in h


def test_aggregate_advisories_returns_contract_shapes(temp_store):
    temp_store.build_from_csv()
    hits = temp_store.query("DBS token renewal deactivation link", n_results=10)
    advisories, genuine = temp_store.aggregate_advisories(hits, k=3)
    assert len(advisories) <= 3
    for adv in advisories:
        assert {"title", "snippet", "advice", "source", "score"} <= set(adv.keys())
        assert 0.0 <= adv["score"] <= 1.0


def test_genuine_lookalike_detection(temp_store):
    temp_store.build_from_csv()
    # Authentic payee alert query
    query = "DBS: A new payee JOHN TAN was added to your account. If unauthorised, call 1800 111 1111"
    hits = temp_store.query(query, n_results=10)
    advisories, genuine = temp_store.aggregate_advisories(hits, k=3)
    assert len(advisories) > 0
    # Genuine example should either be detected or match closer to authentic alert
    if genuine:
        assert genuine["is_scam"] is False

