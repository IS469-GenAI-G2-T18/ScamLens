"""Programmatic Checks & Verifiable Verification (Section 1 & Course Slides RQ1).

Hierarchical ladder: Programmatic Checks -> Verifiable Rewards -> LLM-as-a-Judge -> Human Evaluation.
Deterministic, code-based evaluators running before model-based judges:
1. Schema Adherence: Programmatically validates that outputs emitted via `submit_verdict` strictly
   conform to the expected JSON schema, required keys, and types.
2. Deterministic Citation Verification (Layer 1 Reviewer): Checks that every cited evidence tag
   ('T1', 'H1', etc.) exists in the recorded execution trace. Computes the percentage of
   hallucinated / phantom citation tags.
3. Task Success & Classification Metrics (RQ1 Accuracy from Course Slides):
   - Recall: % of scams caught
   - Precision: % of "scam" verdicts that were really scams
   - F1 (3-class macro): Balance across scam, unsure, genuine
   - FPR on urgent genuine: % of real but urgent messages wrongly flagged
   - Unsure rate: Shows the system isn't avoiding errors by hedging

No surface n-gram overlap metrics (BLEU, ROUGE) are used for generative reasoning.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

URGENT_KEYWORDS = re.compile(
    r"\b(?:urgent|immediately|expir(?:e|ing|ed)|asap|24 hours|suspended|action required|now)\b",
    re.IGNORECASE,
)

# ==============================================================================
# 1. Schema Adherence Evaluator
# ==============================================================================

EXPECTED_VERDICT_SCHEMA: dict[str, Any] = {
    "required_keys": ["risk", "findings", "could_not_check", "next_steps"],
    "valid_risks": {"likely_scam", "likely_genuine", "unsure", "safe", "suspicious", "malicious"},
}


@dataclass
class SchemaAdherenceResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "errors": self.errors,
        }


@dataclass
class SchemaAdherenceReport:
    total_runs: int
    valid_runs: int
    schema_adherence_rate: float
    error_summary: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "valid_runs": self.valid_runs,
            "schema_adherence_rate": round(self.schema_adherence_rate, 4),
            "error_summary": self.error_summary,
        }


def validate_verdict_schema(verdict_data: dict[str, Any] | Any) -> SchemaAdherenceResult:
    """Programmatically validates that submit_verdict output strictly conforms to JSON schema, keys, and types."""
    errors: list[str] = []

    if verdict_data is None:
        return SchemaAdherenceResult(is_valid=False, errors=["Verdict is None / missing"])

    if hasattr(verdict_data, "model_dump"):
        data = verdict_data.model_dump()
    elif isinstance(verdict_data, dict):
        data = verdict_data
    else:
        return SchemaAdherenceResult(is_valid=False, errors=[f"Unexpected verdict object type: {type(verdict_data)}"])

    # Required keys check
    for req in EXPECTED_VERDICT_SCHEMA["required_keys"]:
        if req not in data:
            errors.append(f"Missing required key '{req}'")

    # Risk type and value validation
    risk_val = data.get("risk")
    if risk_val is None:
        errors.append("Field 'risk' cannot be None")
    elif not isinstance(risk_val, str):
        errors.append(f"Field 'risk' must be a string, got {type(risk_val).__name__}")
    else:
        clean_risk = risk_val.strip().lower()
        if clean_risk not in EXPECTED_VERDICT_SCHEMA["valid_risks"]:
            errors.append(
                f"Invalid risk value '{risk_val}'; expected one of {sorted(EXPECTED_VERDICT_SCHEMA['valid_risks'])}"
            )

    # Findings validation
    findings = data.get("findings")
    if findings is None:
        errors.append("Field 'findings' cannot be None")
    elif not isinstance(findings, list):
        errors.append(f"Field 'findings' must be a list, got {type(findings).__name__}")
    else:
        for idx, item in enumerate(findings):
            if hasattr(item, "model_dump"):
                item_dict = item.model_dump()
            elif isinstance(item, dict):
                item_dict = item
            else:
                errors.append(f"findings[{idx}] must be a dict/object, got {type(item).__name__}")
                continue

            if "claim" not in item_dict:
                errors.append(f"findings[{idx}] missing required 'claim' field")
            elif not isinstance(item_dict["claim"], str):
                errors.append(f"findings[{idx}].claim must be a string")

            if "evidence" not in item_dict:
                errors.append(f"findings[{idx}] missing required 'evidence' field")
            elif not isinstance(item_dict["evidence"], list):
                errors.append(f"findings[{idx}].evidence must be a list of citation strings")
            else:
                for e_idx, e_val in enumerate(item_dict["evidence"]):
                    if not isinstance(e_val, str):
                        errors.append(f"findings[{idx}].evidence[{e_idx}] must be a string tag (e.g. 'T1')")

    # could_not_check validation
    could_not_check = data.get("could_not_check")
    if could_not_check is None:
        errors.append("Field 'could_not_check' cannot be None")
    elif not isinstance(could_not_check, list):
        errors.append(f"Field 'could_not_check' must be a list, got {type(could_not_check).__name__}")
    else:
        for idx, item in enumerate(could_not_check):
            if not isinstance(item, str):
                errors.append(f"could_not_check[{idx}] must be a string")

    # next_steps validation
    next_steps = data.get("next_steps")
    if next_steps is None:
        errors.append("Field 'next_steps' cannot be None")
    elif not isinstance(next_steps, list):
        errors.append(f"Field 'next_steps' must be a list, got {type(next_steps).__name__}")
    else:
        for idx, item in enumerate(next_steps):
            if not isinstance(item, str):
                errors.append(f"next_steps[{idx}] must be a string")

    return SchemaAdherenceResult(is_valid=(len(errors) == 0), errors=errors)


def evaluate_schema_adherence(runs: Sequence[dict[str, Any] | Any]) -> SchemaAdherenceReport:
    """Evaluates JSON schema adherence across a batch of agent runs."""
    total = len(runs)
    if total == 0:
        return SchemaAdherenceReport(total_runs=0, valid_runs=0, schema_adherence_rate=1.0)

    valid_count = 0
    err_summary: list[dict[str, Any]] = []

    for r in runs:
        r_dict = r.model_dump() if hasattr(r, "model_dump") else dict(r)
        verdict = r_dict.get("verdict")
        res = validate_verdict_schema(verdict)
        if res.is_valid:
            valid_count += 1
        else:
            err_summary.append({
                "run_id": r_dict.get("run_id"),
                "message_id": r_dict.get("message_id"),
                "errors": res.errors,
            })

    rate = valid_count / total
    return SchemaAdherenceReport(
        total_runs=total,
        valid_runs=valid_count,
        schema_adherence_rate=rate,
        error_summary=err_summary,
    )


# ==============================================================================
# 2. Deterministic Citation Verification (Layer 1 Reviewer)
# ==============================================================================

def extract_evidence_ids_from_trace(trace_events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Extracts all valid evidence IDs ('T1', 'H1', etc.) from recorded execution trace events."""
    evidence_pool: dict[str, dict[str, Any]] = {}

    for e in trace_events:
        t_type = e.get("type")
        data = e.get("data", {})

        if t_type == "tool_call":
            ev_id = data.get("id")
            name = data.get("name")
            if ev_id and name != "submit_verdict":
                evidence_pool[ev_id] = {
                    "source": "tool",
                    "tool": name,
                    "args": data.get("args"),
                    "result": data.get("result", {}),
                }

        elif t_type == "guardrail":
            notes = data.get("notes", [])
            for n in notes:
                if isinstance(n, dict) and "id" in n:
                    evidence_pool[n["id"]] = {
                        "source": "harness",
                        "kind": n.get("kind"),
                        "text": n.get("text", ""),
                    }

    return evidence_pool


@dataclass
class DeterministicCitationMetric:
    total_cited_tags: int
    valid_cited_tags: int
    hallucinated_cited_tags: int
    hallucinated_citation_rate_pct: float
    citation_grounding_pass_rate: float
    grounded_findings_count: int = 0
    total_findings_count: int = 0
    hallucinated_tags_list: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cited_tags": self.total_cited_tags,
            "valid_cited_tags": self.valid_cited_tags,
            "hallucinated_cited_tags": self.hallucinated_cited_tags,
            "hallucinated_citation_rate_pct": round(self.hallucinated_citation_rate_pct, 2),
            "citation_grounding_pass_rate": round(self.citation_grounding_pass_rate, 4),
            "grounded_findings_count": self.grounded_findings_count,
            "total_findings_count": self.total_findings_count,
            "hallucinated_tags_list": self.hallucinated_tags_list,
        }


def verify_trace_citations(
    runs: Sequence[dict[str, Any] | Any],
    traces: dict[str, list[dict[str, Any]]] | None = None,
) -> DeterministicCitationMetric:
    """Verifies that every cited evidence tag ('T1', 'H1', etc.) exists in the recorded execution trace.
    
    Computes total cited tags, valid cited tags, phantom/hallucinated tags, and the hallucination rate (%).
    """
    traces_map = traces or {}
    total_cited_tags = 0
    valid_cited_tags = 0
    hallucinated_tags: list[str] = []
    total_findings = 0
    grounded_findings = 0

    for r in runs:
        r_dict = r.model_dump() if hasattr(r, "model_dump") else dict(r)
        r_id = str(r_dict.get("run_id"))
        trace_events = traces_map.get(r_id, [])
        ev_pool = extract_evidence_ids_from_trace(trace_events)

        verdict = r_dict.get("verdict") or {}
        findings = verdict.get("findings", []) if isinstance(verdict, dict) else getattr(verdict, "findings", [])

        for f in findings:
            f_dict = f if isinstance(f, dict) else f.model_dump() if hasattr(f, "model_dump") else {}
            cites = f_dict.get("evidence", [])
            if not isinstance(cites, list):
                cites = [str(cites)]

            total_findings += 1
            finding_has_hallucination = False

            for tag in cites:
                tag_str = str(tag).strip()
                if not tag_str:
                    continue
                total_cited_tags += 1
                if tag_str in ev_pool:
                    valid_cited_tags += 1
                else:
                    hallucinated_tags.append(tag_str)
                    finding_has_hallucination = True

            if cites and not finding_has_hallucination:
                grounded_findings += 1

    hallucinated_count = len(hallucinated_tags)
    hallucinated_pct = (hallucinated_count / total_cited_tags * 100.0) if total_cited_tags > 0 else 0.0
    pass_rate = (grounded_findings / total_findings) if total_findings > 0 else 1.0

    return DeterministicCitationMetric(
        total_cited_tags=total_cited_tags,
        valid_cited_tags=valid_cited_tags,
        hallucinated_cited_tags=hallucinated_count,
        hallucinated_citation_rate_pct=hallucinated_pct,
        citation_grounding_pass_rate=pass_rate,
        grounded_findings_count=grounded_findings,
        total_findings_count=total_findings,
        hallucinated_tags_list=hallucinated_tags,
    )


# ==============================================================================
# 3. Task Success & Multi-Class Classification Metrics (Safe, Suspicious, Malicious)
# ==============================================================================

def normalize_verdict_class(val: str | None) -> str:
    """Maps various system / dataset labels to canonical 3 classes: Safe, Suspicious, Malicious."""
    if not val:
        return "Unknown"
    v = str(val).strip().lower()
    if v in ("likely_genuine", "genuine", "safe", "legitimate", "ham", "clean", "benign"):
        return "Safe"
    if v in ("unsure", "suspicious", "uncertain", "review", "inconclusive"):
        return "Suspicious"
    if v in ("likely_scam", "scam", "malicious", "fraud", "phishing", "spam"):
        return "Malicious"
    return "Unknown"


def normalize_ground_truth(val: str | None) -> str:
    """Maps dataset ground truth labels to Safe, Suspicious, Malicious."""
    return normalize_verdict_class(val)


@dataclass
class ClassMetric:
    label: str
    support: int
    precision: float | None
    recall: float | None
    f1_score: float | None
    tp: int
    fp: int
    fn: int
    tn: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "support": self.support,
            "precision": round(self.precision, 4) if self.precision is not None else None,
            "recall": round(self.recall, 4) if self.recall is not None else None,
            "f1_score": round(self.f1_score, 4) if self.f1_score is not None else None,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
        }


@dataclass
class CategoricalMetrics:
    classes: list[str]
    confusion_matrix: dict[str, dict[str, int]]
    per_class: dict[str, ClassMetric]
    macro_precision: float | None
    macro_recall: float | None
    macro_f1: float | None
    accuracy: float | None
    total_samples: int
    scam_recall: float | None = None
    scam_precision: float | None = None
    unsure_rate: float = 0.0
    fpr_on_urgent_genuine: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "classes": self.classes,
            "confusion_matrix": self.confusion_matrix,
            "per_class": {k: v.to_dict() for k, v in self.per_class.items()},
            "macro_precision": round(self.macro_precision, 4) if self.macro_precision is not None else None,
            "macro_recall": round(self.macro_recall, 4) if self.macro_recall is not None else None,
            "macro_f1": round(self.macro_f1, 4) if self.macro_f1 is not None else None,
            "accuracy": round(self.accuracy, 4) if self.accuracy is not None else None,
            "total_samples": self.total_samples,
            "scam_recall": round(self.scam_recall, 4) if self.scam_recall is not None else None,
            "scam_precision": round(self.scam_precision, 4) if self.scam_precision is not None else None,
            "unsure_rate": round(self.unsure_rate, 4),
            "fpr_on_urgent_genuine": (
                round(self.fpr_on_urgent_genuine, 4) if self.fpr_on_urgent_genuine is not None else None
            ),
        }


def compute_categorical_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    classes: Sequence[str] = ("Safe", "Suspicious", "Malicious"),
    urgent_flags: Sequence[bool] | None = None,
) -> CategoricalMetrics:
    """Computes exact Accuracy, per-class Precision/Recall/F1, unweighted Macro-F1 across 3 classes,
    FPR on urgent genuine, and unsure rate (from Course Slides RQ1).
    """
    n = len(y_true)
    classes_list = list(classes)

    matrix: dict[str, dict[str, int]] = {
        c: {c2: 0 for c2 in classes_list + ["Other"]} for c in classes_list + ["Other"]
    }

    correct_count = 0
    unsure_count = 0

    urgent_genuine_total = 0
    urgent_genuine_false_positives = 0

    urg_list = list(urgent_flags) if urgent_flags is not None else [False] * n

    for yt, yp, is_urg in zip(y_true, y_pred, urg_list):
        actual = yt if yt in matrix else "Other"
        pred = yp if yp in matrix[actual] else "Other"
        matrix[actual][pred] += 1
        if yt == yp:
            correct_count += 1
        if pred == "Suspicious":
            unsure_count += 1

        # Check FPR on urgent genuine
        if actual == "Safe" and is_urg:
            urgent_genuine_total += 1
            if pred == "Malicious":
                urgent_genuine_false_positives += 1

    accuracy = correct_count / n if n > 0 else None
    unsure_rate = unsure_count / n if n > 0 else 0.0
    # None, not 0%, when there are no urgent genuine messages to raise a false alarm on.
    fpr_urgent = urgent_genuine_false_positives / urgent_genuine_total if urgent_genuine_total > 0 else None

    per_class: dict[str, ClassMetric] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []

    for c in classes_list:
        tp = matrix[c][c]
        fp = sum(matrix[actual][c] for actual in matrix if actual != c)
        fn = sum(matrix[c][pred] for pred in matrix[c] if pred != c)
        tn = n - (tp + fp + fn)
        support = tp + fn

        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if support == 0 else 0.0)
        rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if support == 0 else 0.0)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        # Average only over classes some message really belongs to. A class nobody is labelled as (such as
        # "Suspicious" in a scam/genuine test set) has F1 0 whatever the system does, and would drag the mean down.
        if support > 0:
            precisions.append(prec)
            recalls.append(rec)
            f1s.append(f1)

        per_class[c] = ClassMetric(
            label=c,
            support=support,
            precision=prec,
            recall=rec,
            f1_score=f1,
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
        )

    macro_prec = sum(precisions) / len(precisions) if precisions else None
    macro_rec = sum(recalls) / len(recalls) if recalls else None
    macro_f1 = sum(f1s) / len(f1s) if f1s else None

    scam_rec = per_class.get("Malicious", per_class[classes_list[0]]).recall
    scam_prec = per_class.get("Malicious", per_class[classes_list[0]]).precision

    return CategoricalMetrics(
        classes=classes_list,
        confusion_matrix=matrix,
        per_class=per_class,
        macro_precision=macro_prec,
        macro_recall=macro_rec,
        macro_f1=macro_f1,
        accuracy=accuracy,
        total_samples=n,
        scam_recall=scam_rec,
        scam_precision=scam_prec,
        unsure_rate=unsure_rate,
        fpr_on_urgent_genuine=fpr_urgent,
    )


@dataclass
class ClassificationReport:
    total_evaluated: int
    categorical: CategoricalMetrics

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_evaluated": self.total_evaluated,
            "categorical": self.categorical.to_dict(),
        }


def evaluate_classification(
    runs: Sequence[dict[str, Any] | Any],
    ground_truth_map: dict[str, str] | None = None,
    messages: Sequence[dict[str, Any]] | None = None,
) -> ClassificationReport:
    """Evaluates task accuracy, Precision, Recall, Macro-F1, FPR on urgent genuine, and unsure rate."""
    y_true: list[str] = []
    y_pred: list[str] = []
    urgent_flags: list[bool] = []

    msg_map = {str(m.get("id")): m for m in messages or [] if m.get("id")}

    for r in runs:
        r_dict = r.model_dump() if hasattr(r, "model_dump") else dict(r)
        m_id = str(r_dict.get("message_id"))

        truth_raw = None
        if "truth" in r_dict:
            truth_raw = r_dict["truth"]
        elif ground_truth_map and m_id in ground_truth_map:
            truth_raw = ground_truth_map[m_id]
        elif m_id in msg_map:
            truth_raw = msg_map[m_id].get("label")

        if not truth_raw:
            continue

        c_true = normalize_ground_truth(truth_raw)

        verdict = r_dict.get("verdict")
        pred_raw = None
        if isinstance(verdict, dict):
            pred_raw = verdict.get("risk")
        elif hasattr(verdict, "risk"):
            pred_raw = verdict.risk

        c_pred = normalize_verdict_class(pred_raw)

        # Check urgency
        msg = msg_map.get(m_id, {})
        text = str(msg.get("text", ""))
        is_urg = bool(msg.get("is_urgent")) or bool(URGENT_KEYWORDS.search(text))

        y_true.append(c_true)
        y_pred.append(c_pred)
        urgent_flags.append(is_urg)

    cat_metrics = compute_categorical_metrics(y_true, y_pred, urgent_flags=urgent_flags)
    return ClassificationReport(
        total_evaluated=len(y_true),
        categorical=cat_metrics,
    )


# ==============================================================================
# Aggregate Programmatic Verification Report (Section 1)
# ==============================================================================

@dataclass
class ProgrammaticVerificationReport:
    schema_adherence: SchemaAdherenceReport
    citations: DeterministicCitationMetric
    classification: ClassificationReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_adherence": self.schema_adherence.to_dict(),
            "citations": self.citations.to_dict(),
            "classification": self.classification.to_dict(),
        }


def evaluate_programmatic_verification(
    runs: Sequence[dict[str, Any] | Any],
    traces: dict[str, list[dict[str, Any]]] | None = None,
    ground_truth_map: dict[str, str] | None = None,
    messages: Sequence[dict[str, Any]] | None = None,
) -> ProgrammaticVerificationReport:
    """Executes all deterministic programmatic checks (Section 1 & Slides RQ1)."""
    schema_rep = evaluate_schema_adherence(runs)
    cit_metric = verify_trace_citations(runs, traces=traces)
    class_rep = evaluate_classification(runs, ground_truth_map=ground_truth_map, messages=messages)

    return ProgrammaticVerificationReport(
        schema_adherence=schema_rep,
        citations=cit_metric,
        classification=class_rep,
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
