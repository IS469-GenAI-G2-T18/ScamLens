"""Tests for Member 3's query rewriter and low-confidence handling."""
from __future__ import annotations

import pytest

from scamlens_tools.query_rewriter import (
    analyze_and_rewrite_query,
    clean_query_text,
    should_trigger_rewrite,
)


def test_clean_query_text_removes_boilerplate():
    raw = "Does this message look like any police advisory for bank account locked within 24h?"
    cleaned = clean_query_text(raw)
    assert not cleaned.lower().startswith("does this message")
    assert "bank account locked" in cleaned


def test_theme_expansion_friend_family():
    raw = "son messaged from a new number asking for urgent transfer"
    res = analyze_and_rewrite_query(raw)
    assert res.was_rewritten is True
    assert res.matched_theme == "impersonation_friend_family"
    assert "fake" in res.rewritten_query or "friend" in res.rewritten_query


def test_theme_expansion_parcel():
    raw = "delivery failed SMS with link asking card details"
    res = analyze_and_rewrite_query(raw)
    assert res.was_rewritten is True
    assert res.matched_theme == "parcel_phishing"
    assert "redelivery" in res.rewritten_query or "fee" in res.rewritten_query


def test_low_confidence_trigger():
    assert should_trigger_rewrite(top_score=0.35, match_level="weak") is True
    assert should_trigger_rewrite(top_score=0.15, match_level="none") is True
    assert should_trigger_rewrite(top_score=0.65, match_level="strong") is False

