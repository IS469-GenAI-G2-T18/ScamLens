"""Classification & Domain Security Metrics (Module 1 / Course Slides RQ1).

Covers:
- Schema Adherence
- Deterministic Citation Verification (Layer 1 Reviewer)
- Task Success & Classification Metrics (Safe, Suspicious, Malicious)
- Recall, Precision, Macro-F1, FPR on urgent genuine, and Unsure rate
"""
from __future__ import annotations

from .programmatic import (
    CategoricalMetrics,
    ClassificationReport,
    ClassMetric,
    DeterministicCitationMetric,
    ProgrammaticVerificationReport,
    SchemaAdherenceReport,
    SchemaAdherenceResult,
    compute_categorical_metrics,
    evaluate_classification,
    evaluate_programmatic_verification,
    evaluate_schema_adherence,
    extract_evidence_ids_from_trace,
    normalize_ground_truth,
    normalize_verdict_class,
    validate_verdict_schema,
    verify_trace_citations,
)

__all__ = [
    "validate_verdict_schema",
    "evaluate_schema_adherence",
    "SchemaAdherenceResult",
    "SchemaAdherenceReport",
    "extract_evidence_ids_from_trace",
    "verify_trace_citations",
    "DeterministicCitationMetric",
    "normalize_verdict_class",
    "normalize_ground_truth",
    "ClassMetric",
    "CategoricalMetrics",
    "ClassificationReport",
    "compute_categorical_metrics",
    "evaluate_classification",
    "ProgrammaticVerificationReport",
    "evaluate_programmatic_verification",
]
