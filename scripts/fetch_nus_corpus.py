"""Download and extract genuine Singapore SMS messages from the NUS SMS Corpus.

The National University of Singapore (NUS) SMS Corpus contains over 55,000 real SMS messages,
including ~10,000 collected in Singapore. This script downloads the official XML release,
filters for Singapore messages (<country>SG</country>), cleans conversational text,
and exports them in ScamLens's training format.

Source: https://github.com/kite1988/nus-sms-corpus

Usage:
    python scripts/fetch_nus_corpus.py
    python scripts/fetch_nus_corpus.py --limit 1000
    python scripts/fetch_nus_corpus.py --limit 0  # export all ~9,000 clean SG messages
    python scripts/fetch_nus_corpus.py --merge-seed  # also creates sg_messages_expanded.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import re
import sys
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP_URL = "https://raw.githubusercontent.com/kite1988/nus-sms-corpus/master/smsCorpus_en_xml_2015.03.09_all.zip"
DEFAULT_OUTPUT = ROOT / "mcp" / "data" / "training" / "sources" / "nus_sg_ham.csv"
SEED_CSV = ROOT / "mcp" / "data" / "training" / "sources" / "sg_messages.csv"
EXPANDED_CSV = ROOT / "mcp" / "data" / "training" / "sources" / "sg_messages_expanded.csv"


def download_corpus_xml(url: str = DEFAULT_ZIP_URL) -> str:
    """Download NUS corpus zip archive and return the decompressed XML text."""
    print(f"Downloading NUS SMS Corpus from {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "ScamLens-Dataset-Ingest/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        zip_bytes = resp.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        xml_filenames = [n for n in z.namelist() if n.endswith(".xml")]
        if not xml_filenames:
            raise RuntimeError("No XML file found in NUS SMS Corpus zip archive")
        xml_name = xml_filenames[0]
        print(f"Extracting {xml_name} ({len(zip_bytes) / 1024 / 1024:.2f} MB)...")
        return z.read(xml_name).decode("utf-8", errors="ignore")


def clean_text(text: str) -> str:
    """Clean conversational SMS text while preserving authentic Singlish vocabulary."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_sg_messages(
    xml_text: str,
    min_words: int = 3,
    min_chars: int = 10,
) -> list[str]:
    """Parse XML and extract clean, unique Singapore messages."""
    print("Parsing XML corpus...")
    root = ET.fromstring(xml_text)
    messages = root.findall("message")
    print(f"Total corpus messages in file: {len(messages)}")

    clean_texts: list[str] = []
    seen = set()

    for m in messages:
        country_elem = m.find(".//country")
        if country_elem is None or (country_elem.text or "").strip().upper() != "SG":
            continue

        text_elem = m.find("text")
        if text_elem is None or not text_elem.text:
            continue

        cleaned = clean_text(text_elem.text)
        if len(cleaned) < min_chars:
            continue
        if len(cleaned.split()) < min_words:
            continue

        normalized_key = cleaned.lower()
        if normalized_key in seen:
            continue
        seen.add(normalized_key)
        clean_texts.append(cleaned)

    print(f"Found {len(clean_texts)} unique, valid Singapore messages.")
    return clean_texts


def export_csv(
    texts: list[str],
    output_path: Path,
    limit: int = 1000,
    seed: int = 42,
) -> int:
    """Export cleaned messages to CSV in ScamLens training schema."""
    if limit > 0 and limit < len(texts):
        rng = random.Random(seed)
        sampled = rng.sample(texts, limit)
    else:
        sampled = texts

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "label", "scam_type", "origin", "source_url"])
        for idx, text in enumerate(sampled, start=1):
            writer.writerow([
                f"nus_{idx:05d}",
                text,
                "genuine",
                "personal",
                "nus_sms_corpus",
                "https://github.com/kite1988/nus-sms-corpus",
            ])

    print(f"Exported {len(sampled)} rows to {output_path}")
    return len(sampled)


def merge_with_seed(
    nus_csv_path: Path,
    seed_csv_path: Path = SEED_CSV,
    expanded_csv_path: Path = EXPANDED_CSV,
) -> int:
    """Merge NUS genuine messages with original sg_messages.csv seed dataset."""
    if not seed_csv_path.exists():
        print(f"Seed file {seed_csv_path} not found, skipping merge.")
        return 0

    rows: list[list[str]] = []
    with open(seed_csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        for r in reader:
            if r:
                rows.append(r)

    seed_count = len(rows)

    with open(nus_csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for r in reader:
            if r:
                rows.append(r)

    with open(expanded_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)

    print(f"Merged {seed_count} seed rows + {len(rows) - seed_count} NUS rows into {expanded_csv_path} (total {len(rows)} rows).")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description="Extract genuine Singapore SMS from NUS SMS Corpus.")
    parser.add_argument("--url", default=DEFAULT_ZIP_URL, help="URL to NUS SMS corpus zip archive")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path")
    parser.add_argument("--limit", type=int, default=1000, help="Number of rows to sample (0 for all)")
    parser.add_argument("--min-words", type=int, default=3, help="Minimum word count filter")
    parser.add_argument("--min-chars", type=int, default=10, help="Minimum character length filter")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    parser.add_argument("--merge-seed", action="store_true", help="Merge into sg_messages_expanded.csv")
    args = parser.parse_args()

    xml_text = download_corpus_xml(args.url)
    texts = extract_sg_messages(xml_text, min_words=args.min_words, min_chars=args.min_chars)
    exported_count = export_csv(texts, args.output, limit=args.limit, seed=args.seed)

    if args.merge_seed:
        merge_with_seed(args.output)

    print(f"\nDone! Successfully processed NUS SMS Corpus ({exported_count} messages exported).")


if __name__ == "__main__":
    main()

