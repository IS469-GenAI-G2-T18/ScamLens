"""Tests for scripts/fetch_nus_corpus.py."""
import csv
import io
import tempfile
from pathlib import Path

from scripts.fetch_nus_corpus import clean_text, extract_sg_messages, export_csv, merge_with_seed

SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<smsCorpus date="2015.03.09">
  <message id="1">
    <text>Bugis oso near wat, lets meet there la</text>
    <source><userProfile><country>SG</country></userProfile></source>
  </message>
  <message id="2">
    <text>Hey are you free for dinner at Jurong Point tonight?</text>
    <source><userProfile><country>SG</country></userProfile></source>
  </message>
  <message id="3">
    <text>ok</text>
    <source><userProfile><country>SG</country></userProfile></source>
  </message>
  <message id="4">
    <text>This is from USA not Singapore</text>
    <source><userProfile><country>USA</country></userProfile></source>
  </message>
</smsCorpus>
"""


def test_clean_text():
    raw = "  Hello \t \n world   la  \x00 "
    assert clean_text(raw) == "Hello world la"


def test_extract_sg_messages():
    extracted = extract_sg_messages(SAMPLE_XML, min_words=3, min_chars=10)
    # Message 1 and 2 should be extracted; 3 is too short; 4 is USA
    assert len(extracted) == 2
    assert "Bugis oso near wat, lets meet there la" in extracted
    assert "Hey are you free for dinner at Jurong Point tonight?" in extracted


def test_export_csv_and_merge():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        nus_csv = tmp_path / "nus_sg_ham.csv"
        seed_csv = tmp_path / "sg_messages.csv"
        expanded_csv = tmp_path / "sg_messages_expanded.csv"

        # Create dummy seed CSV
        with open(seed_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "text", "label", "scam_type", "origin", "source_url"])
            w.writerow(["sg001", "DBS: Account locked. Verify link", "scam", "bank_phishing", "verbatim", ""])

        # Export sample NUS messages
        messages = ["Bugis oso near wat, lets meet there la", "Hey are you free for dinner at Jurong Point tonight?"]
        count = export_csv(messages, nus_csv, limit=2)
        assert count == 2
        assert nus_csv.exists()

        # Check export schema
        with open(nus_csv, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))
            assert len(reader) == 2
            assert reader[0]["label"] == "genuine"
            assert reader[0]["scam_type"] == "personal"
            assert reader[0]["origin"] == "nus_sms_corpus"

        # Merge with seed
        total = merge_with_seed(nus_csv, seed_csv_path=seed_csv, expanded_csv_path=expanded_csv)
        assert total == 3
        with open(expanded_csv, "r", encoding="utf-8") as f:
            merged = list(csv.DictReader(f))
            assert len(merged) == 3
            assert merged[0]["id"] == "sg001"
            assert merged[1]["id"] == "nus_00001"

