"""Classification & Domain Security Metrics (Module 1).

Covers:
1. Asymmetric Risk: False Negative Rate (FNR) constrained to False Positive Rate (FPR) <= 1%.
   Missing a scam is significantly more critical than false-flagging a safe message.
2. Multi-class Categorical Metrics: Precision, Recall, and Macro-F1 across categorical
   verdict classifications ('Safe', 'Suspicious', 'Malicious').
3. Confidence Calibration: Brier Score and Expected Calibration Error (ECE) measuring the
   mean squared error between predicted scam probabilities and binary outcomes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence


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
class AsymmetricRiskMetric:
    target_fpr: float
    fnr_at_target_fpr: float | None
    achieved_fpr: float | None
    operating_threshold: float | None
    is_achievable: bool
    total_positives: int
    total_negatives: int
    operating_point_summary: str
    roc_points: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_fpr": self.target_fpr,
            "fnr_at_target_fpr": round(self.fnr_at_target_fpr, 4) if self.fnr_at_target_fpr is not None else None,
            "achieved_fpr": round(self.achieved_fpr, 4) if self.achieved_fpr is not None else None,
            "operating_threshold": round(self.operating_threshold, 4) if self.operating_threshold is not None else None,
            "is_achievable": self.is_achievable,
            "total_positives": self.total_positives,
            "total_negatives": self.total_negatives,
            "operating_point_summary": self.operating_point_summary,
        }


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
        }


@dataclass
class ReliabilityBin:
    bin_index: int
    range_min: float
    range_max: float
    sample_count: int
    mean_confidence: float | None
    accuracy_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "bin": self.bin_index,
            "range": [round(self.range_min, 2), round(self.range_max, 2)],
            "count": self.sample_count,
            "mean_confidence": round(self.mean_confidence, 4) if self.mean_confidence is not None else None,
            "accuracy_rate": round(self.accuracy_rate, 4) if self.accuracy_rate is not None else None,
        }


@dataclass
class CalibrationMetric:
    brier_score: float | None
    expected_calibration_error: float | None
    sample_count: int
    bins: list[ReliabilityBin] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "brier_score": round(self.brier_score, 4) if self.brier_score is not None else None,
            "expected_calibration_error": round(self.expected_calibration_error, 4) if self.expected_calibration_error is not None else None,
            "sample_count": self.sample_count,
            "bins": [b.to_dict() for b in self.bins],
        }


@dataclass
class ClassificationReport:
    categorical: CategoricalMetrics
    asymmetric_risk: AsymmetricRiskMetric
    calibration: CalibrationMetric

    def to_dict(self) -> dict[str, Any]:
        return {
            "categorical": self.categorical.to_dict(),
            "asymmetric_risk": self.asymmetric_risk.to_dict(),
            "calibration": self.calibration.to_dict(),
        }


def compute_asymmetric_risk(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    target_fpr: float = 0.01,
) -> AsymmetricRiskMetric:
    """Calculates False Negative Rate (FNR) constrained to FPR <= target_fpr (default 1%).

    Args:
        y_true: Binary ground truth (1 for scam/malicious, 0 for genuine/safe).
        y_prob: Continuous predicted scam likelihood (0.0 to 1.0).
        target_fpr: Constrained maximum False Positive Rate (default 0.01 = 1%).
    """
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have matching lengths.")

    total_p = sum(1 for y in y_true if y == 1)
    total_n = sum(1 for y in y_true if y == 0)

    if total_p == 0 or total_n == 0:
        return AsymmetricRiskMetric(
            target_fpr=target_fpr,
            fnr_at_target_fpr=None,
            achieved_fpr=None,
            operating_threshold=None,
            is_achievable=False,
            total_positives=total_p,
            total_negatives=total_n,
            operating_point_summary="Insufficient positive or negative samples to compute constrained FPR/FNR.",
            roc_points=[],
        )

    # Candidate thresholds: sorted unique predicted probabilities plus boundary 1.0 + eps
    thresholds = sorted(set(y_prob), reverse=True)
    if not thresholds or thresholds[-1] > 0.0:
        thresholds.append(0.0)
    thresholds.insert(0, 1.01)

    points: list[dict[str, float]] = []
    best_threshold: float | None = None
    best_fpr: float | None = None
    best_fnr: float | None = None

    for th in thresholds:
        fp = sum(1 for yt, yp in zip(y_true, y_prob) if yt == 0 and yp >= th)
        tn = total_n - fp
        tp = sum(1 for yt, yp in zip(y_true, y_prob) if yt == 1 and yp >= th)
        fn = total_p - tp

        fpr = fp / total_n
        fnr = fn / total_p
        points.append({"threshold": th, "fpr": fpr, "fnr": fnr, "tp": tp, "fp": fp, "fn": fn, "tn": tn})

        if fpr <= target_fpr:
            # We want to minimize FNR while keeping FPR <= target_fpr
            if best_fnr is None or fnr < best_fnr:
                best_fnr = fnr
                best_fpr = fpr
                best_threshold = th

    achievable = best_fnr is not None
    summary = (
        f"At FPR <= {target_fpr * 100:.1f}%, operating threshold is {best_threshold:.3f} "
        f"yielding FNR = {best_fnr * 100:.2f}% (Achieved FPR = {best_fpr * 100:.2f}%)"
        if achievable and best_threshold is not None and best_fnr is not None and best_fpr is not None
        else f"No threshold achieved FPR <= {target_fpr * 100:.1f}% on sample size N={total_n}."
    )

    return AsymmetricRiskMetric(
        target_fpr=target_fpr,
        fnr_at_target_fpr=best_fnr,
        achieved_fpr=best_fpr,
        operating_threshold=best_threshold,
        is_achievable=achievable,
        total_positives=total_p,
        total_negatives=total_n,
        operating_point_summary=summary,
        roc_points=points,
    )


def compute_categorical_metrics(
    y_true: Sequence[str | None],
    y_pred: Sequence[str | None],
    classes: tuple[str, ...] = ("Safe", "Suspicious", "Malicious"),
) -> CategoricalMetrics:
    """Computes confusion matrix, per-class metrics, and macro-F1 over categorical verdicts."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have matching lengths.")

    c_list = list(classes)
    matrix: dict[str, dict[str, int]] = {c: {k: 0 for k in c_list + ["Other"]} for c in c_list}

    valid_samples = 0
    correct_samples = 0

    norm_true = [normalize_ground_truth(yt) for yt in y_true]
    norm_pred = [normalize_verdict_class(yp) for yp in y_pred]

    for yt, yp in zip(norm_true, norm_pred):
        if yt not in matrix:
            continue
        valid_samples += 1
        if yp in matrix[yt]:
            matrix[yt][yp] += 1
        else:
            matrix[yt]["Other"] += 1

        if yt == yp:
            correct_samples += 1

    per_class: dict[str, ClassMetric] = {}
    f1_list: list[float] = []
    p_list: list[float] = []
    r_list: list[float] = []

    for c in c_list:
        tp = matrix[c].get(c, 0)
        # FP is instances where true != c but pred == c
        fp = sum(matrix[other].get(c, 0) for other in c_list if other != c)
        # FN is instances where true == c but pred != c
        fn = sum(count for col, count in matrix[c].items() if col != c)
        # TN is instances where true != c and pred != c
        tn = sum(
            matrix[other][col]
            for other in c_list if other != c
            for col in matrix[other] if col != c
        )
        support = sum(matrix[c].values())

        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if tp == 0 and fp == 0 else 0.0)
        rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if tp == 0 and fn == 0 else 0.0)
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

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

        if support > 0:
            f1_list.append(f1)
            p_list.append(prec)
            r_list.append(rec)

    macro_p = sum(p_list) / len(p_list) if p_list else None
    macro_r = sum(r_list) / len(r_list) if r_list else None
    macro_f1 = sum(f1_list) / len(f1_list) if f1_list else None
    accuracy = correct_samples / valid_samples if valid_samples > 0 else None

    return CategoricalMetrics(
        classes=c_list,
        confusion_matrix=matrix,
        per_class=per_class,
        macro_precision=macro_p,
        macro_recall=macro_r,
        macro_f1=macro_f1,
        accuracy=accuracy,
        total_samples=valid_samples,
    )


def compute_calibration(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    num_bins: int = 5,
) -> CalibrationMetric:
    """Calculates Brier Score and Expected Calibration Error (ECE) with reliability bins.

    Brier score = (1/N) * sum((prob_i - y_i)^2)
    ECE = sum_{m=1}^M (|B_m|/N) * |acc(B_m) - conf(B_m)|
    """
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have matching lengths.")

    n = len(y_true)
    if n == 0:
        return CalibrationMetric(brier_score=None, expected_calibration_error=None, sample_count=0, bins=[])

    # Brier Score
    squared_errors = [(p - y) ** 2 for y, p in zip(y_true, y_prob)]
    brier = sum(squared_errors) / n

    # Reliability Bins for ECE
    bin_size = 1.0 / num_bins
    bins_data: list[ReliabilityBin] = []
    ece = 0.0

    for b in range(num_bins):
        range_min = b * bin_size
        range_max = (b + 1) * bin_size
        # Include upper boundary in last bin
        if b == num_bins - 1:
            indices = [i for i, p in enumerate(y_prob) if range_min <= p <= range_max]
        else:
            indices = [i for i, p in enumerate(y_prob) if range_min <= p < range_max]

        count = len(indices)
        if count > 0:
            mean_conf = sum(y_prob[i] for i in indices) / count
            acc_rate = sum(y_true[i] for i in indices) / count
            ece += (count / n) * abs(acc_rate - mean_conf)
        else:
            mean_conf = None
            acc_rate = None

        bins_data.append(
            ReliabilityBin(
                bin_index=b + 1,
                range_min=range_min,
                range_max=range_max,
                sample_count=count,
                mean_confidence=mean_conf,
                accuracy_rate=acc_rate,
            )
        )

    return CalibrationMetric(
        brier_score=brier,
        expected_calibration_error=ece,
        sample_count=n,
        bins=bins_data,
    )


def evaluate_classification(
    records: Sequence[dict[str, Any]],
    target_fpr: float = 0.01,
) -> ClassificationReport:
    """Evaluates classification metrics from run results and ground truth items.

    Each record can be a dictionary containing:
      - 'truth': label string or int ('scam', 'genuine', 'likely_scam', 1, 0)
      - 'verdict_risk': predicted categorical verdict ('likely_scam', 'unsure', 'likely_genuine')
      - 'probability' (optional): continuous scam probability (float)
    """
    y_true_cat: list[str] = []
    y_pred_cat: list[str] = []

    y_true_bin: list[int] = []
    y_prob: list[float] = []

    for r in records:
        truth_raw = r.get("truth") or r.get("label")
        if truth_raw is None:
            continue
        pred_raw = r.get("verdict_risk") or (r.get("verdict") or {}).get("risk")

        t_cat = normalize_ground_truth(str(truth_raw))
        p_cat = normalize_verdict_class(str(pred_raw) if pred_raw else None)

        y_true_cat.append(t_cat)
        y_pred_cat.append(p_cat)

        # Binary mapping for domain security metrics (Scam=1, Genuine=0, Suspicious treated as non-scam or 0.5)
        is_scam = 1 if t_cat == "Malicious" else 0
        y_true_bin.append(is_scam)

        # Probability derivation
        if "probability" in r and r["probability"] is not None:
            prob = float(r["probability"])
        elif "scam_prob" in r and r["scam_prob"] is not None:
            prob = float(r["scam_prob"])
        else:
            # Calibrated default probabilities based on categorical verdict
            if p_cat == "Malicious":
                prob = 0.95
            elif p_cat == "Suspicious":
                prob = 0.50
            else:
                prob = 0.05
        y_prob.append(prob)

    cat_metrics = compute_categorical_metrics(y_true_cat, y_pred_cat)
    asym_metrics = compute_asymmetric_risk(y_true_bin, y_prob, target_fpr=target_fpr)
    calib_metrics = compute_calibration(y_true_bin, y_prob)

    return ClassificationReport(
        categorical=cat_metrics,
        asymmetric_risk=asym_metrics,
        calibration=calib_metrics,
    )

