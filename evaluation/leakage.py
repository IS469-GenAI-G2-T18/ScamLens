"""Data Leakage Evaluation (Course Slides: Leakage Check).

Measures max similarity between benchmark evaluation messages and training/advisory data:
- Prevents train-test contamination
- Computes embedding / TF-IDF cosine similarity between benchmark texts and corpus
- Flags messages exceeding leakage threshold (e.g., > 0.85)
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence


def _tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"\b[a-zA-Z0-9_\-\.]{3,}\b", text.lower())]


def _compute_cosine_sim(tokens_a: list[str], tokens_b: list[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    vec_a = Counter(tokens_a)
    vec_b = Counter(tokens_b)
    dot = sum(vec_a[w] * vec_b[w] for w in vec_a if w in vec_b)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class LeakagePair:
    benchmark_id: str
    reference_id: str
    similarity: float
    benchmark_snippet: str
    reference_snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "reference_id": self.reference_id,
            "similarity": round(self.similarity, 4),
            "benchmark_snippet": self.benchmark_snippet[:100],
            "reference_snippet": self.reference_snippet[:100],
        }


@dataclass
class LeakageReport:
    max_similarity: float
    mean_similarity: float
    leakage_threshold: float
    flagged_leakage_count: int
    total_benchmark_samples: int
    total_reference_samples: int
    top_similar_pairs: list[LeakagePair] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_similarity": round(self.max_similarity, 4),
            "mean_similarity": round(self.mean_similarity, 4),
            "leakage_threshold": self.leakage_threshold,
            "flagged_leakage_count": self.flagged_leakage_count,
            "total_benchmark_samples": self.total_benchmark_samples,
            "total_reference_samples": self.total_reference_samples,
            "top_similar_pairs": [p.to_dict() for p in self.top_similar_pairs],
        }


def compute_embedding_leakage(
    benchmark_messages: Sequence[dict[str, Any]],
    reference_data: Sequence[dict[str, Any]],
    similarity_threshold: float = 0.85,
) -> LeakageReport:
    """Computes max embedding / text similarity between benchmark and training/advisory data."""
    if not benchmark_messages or not reference_data:
        return LeakageReport(
            max_similarity=0.0,
            mean_similarity=0.0,
            leakage_threshold=similarity_threshold,
            flagged_leakage_count=0,
            total_benchmark_samples=len(benchmark_messages),
            total_reference_samples=len(reference_data),
        )

    ref_tokenized: list[tuple[str, str, list[str]]] = []
    for r in reference_data:
        r_id = str(r.get("id", r.get("title", "ref")))
        r_text = str(r.get("text", r.get("snippet", r.get("body", ""))))
        ref_tokenized.append((r_id, r_text, _tokenize(r_text)))

    max_sim = 0.0
    all_max_sims: list[float] = []
    flagged_pairs: list[LeakagePair] = []

    for b in benchmark_messages:
        b_id = str(b.get("id", "bench"))
        b_text = str(b.get("text", ""))
        b_tokens = _tokenize(b_text)

        b_max = 0.0
        best_ref: tuple[str, str] = ("", "")

        for r_id, r_text, r_tokens in ref_tokenized:
            sim = _compute_cosine_sim(b_tokens, r_tokens)
            if sim > b_max:
                b_max = sim
                best_ref = (r_id, r_text)

        all_max_sims.append(b_max)
        if b_max > max_sim:
            max_sim = b_max

        if b_max >= similarity_threshold:
            flagged_pairs.append(
                LeakagePair(
                    benchmark_id=b_id,
                    reference_id=best_ref[0],
                    similarity=b_max,
                    benchmark_snippet=b_text,
                    reference_snippet=best_ref[1],
                )
            )

    mean_sim = sum(all_max_sims) / len(all_max_sims) if all_max_sims else 0.0
    flagged_pairs.sort(key=lambda x: x.similarity, reverse=True)

    return LeakageReport(
        max_similarity=max_sim,
        mean_similarity=mean_sim,
        leakage_threshold=similarity_threshold,
        flagged_leakage_count=len(flagged_pairs),
        total_benchmark_samples=len(benchmark_messages),
        total_reference_samples=len(reference_data),
        top_similar_pairs=flagged_pairs[:5],
    )


__all__ = [
    "compute_embedding_leakage",
    "LeakageReport",
    "LeakagePair",
]

