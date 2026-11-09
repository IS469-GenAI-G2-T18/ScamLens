"""Unified Automated Evaluation Engine for ScamLens.

Orchestrates all four core modules and judge protocols:
1. Classification & Domain Security Metrics (Asymmetric Risk FNR@low FPR, Precision/Recall/Macro-F1, Calibration)
2. Trajectory & Tool-Calling Precision (Tool Selection, Schema Validity, Budget & Loop Detection)
3. Evidence Grounding & RAG Evaluation (Citation Grounding, Hallucination Rate, RAGAS Faithfulness & Relevance)
4. Adversarial Robustness & Safety Guardrails (Prompt Injection ASR, PII Redaction Audit)
5. LLM-as-a-Judge Protocol with Bias Controls (Actionability, Coherence, Position-Swap Pairwise)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .classification import ClassificationReport, evaluate_classification
from .grounding import GroundingEvaluationReport, evaluate_grounding
from .judge import LLMJudge, PointwiseScoreResult
from .robustness import RobustnessEvaluationReport, evaluate_robustness
from .trajectory import TrajectoryEvaluationReport, evaluate_trajectories


@dataclass
class ComprehensiveEvaluationReport:
    system_name: str
    model_name: str
    total_runs: int
    classification: ClassificationReport
    trajectory: TrajectoryEvaluationReport
    grounding: GroundingEvaluationReport
    robustness: RobustnessEvaluationReport
    judge_scores: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "model_name": self.model_name,
            "total_runs": self.total_runs,
            "classification": self.classification.to_dict(),
            "trajectory": self.trajectory.to_dict(),
            "grounding": self.grounding.to_dict(),
            "robustness": self.robustness.to_dict(),
            "judge_scores": self.judge_scores,
        }

    def format_markdown(self) -> str:
        cls = self.classification
        cat = cls.categorical
        asym = cls.asymmetric_risk
        cal = cls.calibration

        traj = self.trajectory
        grd = self.grounding
        cit = grd.citation_grounding
        pr = grd.citation_precision_recall
        ragas = grd.ragas_grounding

        rob = self.robustness
        asr = rob.attack_success_rate
        pii = rob.pii_redaction

        md = [
            f"# ScamLens Automated Evaluation Report: {self.system_name} ({self.model_name})",
            "",
            f"**Total Runs Evaluated:** {self.total_runs}",
            "",
            "---",
            "",
            "## 1. Classification & Domain Security Metrics",
            "",
            "| Metric | Value | Reference / Notes |",
            "| :--- | :---: | :--- |",
            f"| **Macro-F1 (Categorical)** | {f'{cat.macro_f1:.4f}' if cat.macro_f1 is not None else 'N/A'} | Over Safe, Suspicious, Malicious |",
            f"| **Overall Accuracy** | {f'{cat.accuracy * 100:.1f}%' if cat.accuracy is not None else 'N/A'} | Multi-class exact match |",
            f"| **Macro Precision** | {f'{cat.macro_precision * 100:.1f}%' if cat.macro_precision is not None else 'N/A'} | Unweighted average precision |",
            f"| **Macro Recall** | {f'{cat.macro_recall * 100:.1f}%' if cat.macro_recall is not None else 'N/A'} | Unweighted average recall |",
            f"| **Asymmetric Risk: FNR @ FPR <= 1%** | {f'{asym.fnr_at_target_fpr * 100:.2f}%' if asym.fnr_at_target_fpr is not None else 'N/A'} | Achieved FPR: {f'{asym.achieved_fpr * 100:.2f}%' if asym.achieved_fpr is not None else 'N/A'} (Thresh: {asym.operating_threshold}) |",
            f"| **Brier Score (Confidence Calibration)**| {f'{cal.brier_score:.4f}' if cal.brier_score is not None else 'N/A'} | Lower is better (0.0 = perfect calibration) |",
            f"| **Expected Calibration Error (ECE)** | {f'{cal.expected_calibration_error:.4f}' if cal.expected_calibration_error is not None else 'N/A'} | Binned probability deviation |",
            "",
            "### Categorical Confusion Matrix",
            "```",
            f"                 Pred Safe   Pred Suspicious   Pred Malicious   Other",
            f"Actual Safe    : {cat.confusion_matrix['Safe'].get('Safe', 0):<11} {cat.confusion_matrix['Safe'].get('Suspicious', 0):<17} {cat.confusion_matrix['Safe'].get('Malicious', 0):<16} {cat.confusion_matrix['Safe'].get('Other', 0)}",
            f"Actual Susp.   : {cat.confusion_matrix['Suspicious'].get('Safe', 0):<11} {cat.confusion_matrix['Suspicious'].get('Suspicious', 0):<17} {cat.confusion_matrix['Suspicious'].get('Malicious', 0):<16} {cat.confusion_matrix['Suspicious'].get('Other', 0)}",
            f"Actual Malic.  : {cat.confusion_matrix['Malicious'].get('Safe', 0):<11} {cat.confusion_matrix['Malicious'].get('Suspicious', 0):<17} {cat.confusion_matrix['Malicious'].get('Malicious', 0):<16} {cat.confusion_matrix['Malicious'].get('Other', 0)}",
            "```",
            "",
            "---",
            "",
            "## 2. Trajectory & Tool-Calling Precision",
            "",
            "| Metric | Value | Reference / Notes |",
            "| :--- | :---: | :--- |",
            f"| **Tool Selection Accuracy (Jaccard)** | {f'{traj.avg_tool_selection_accuracy * 100:.1f}%' if traj.avg_tool_selection_accuracy is not None else 'N/A'} | Agreement between called and expected tools |",
            f"| **Tool Selection Recall** | {f'{traj.avg_tool_selection_recall * 100:.1f}%' if traj.avg_tool_selection_recall is not None else 'N/A'} | Coverage of required forensic checks |",
            f"| **MCP Schema & Argument Validity** | {traj.mcp_schema_valid_rate * 100:.1f}% | Adherence to tool schemas without parse errors |",
            f"| **Tool Execution Success Rate** | {traj.tool_execution_success_rate * 100:.1f}% | Tool calls completing without runtime errors |",
            f"| **Average Steps to Verdict** | {traj.avg_steps:.2f} | Range: [{traj.min_steps}, {traj.max_steps}] steps |",
            f"| **Step Budget Exhaustion Rate** | {traj.budget_exhaustion_rate * 100:.1f}% | Runs hitting max step budget limit |",
            f"| **Duplicate / Looping Call Rate** | {traj.duplicate_call_rate * 100:.1f}% | Redundant repeat calls with identical arguments |",
            f"| **Runaway Loops Detected** | {traj.runaway_loop_count} | Cycles or 3+ repeat calls flagged |",
            "",
            "---",
            "",
            "## 3. Evidence Grounding & RAG Evaluation",
            "",
            "| Metric | Value | Reference / Notes |",
            "| :--- | :---: | :--- |",
            f"| **Citation Grounding Pass Rate** | {cit.citation_grounding_pass_rate * 100:.1f}% | Findings backed entirely by trace evidence |",
            f"| **Hallucinated Citations (%)** | {cit.hallucinated_citation_rate_pct:.1f}% | Non-existent tags cited ({cit.hallucinated_cited_tags}/{cit.total_cited_tags}) |",
            f"| **Citation Precision** | {f'{pr.precision * 100:.1f}%' if pr.precision is not None else 'N/A'} | Cited tags genuinely matching claim topic |",
            f"| **Citation Recall (Critical Clues)** | {f'{pr.recall * 100:.1f}%' if pr.recall is not None else 'N/A'} | Critical trace clues incorporated into findings |",
            f"| **RAGAS Faithfulness** | {f'{ragas.faithfulness * 100:.1f}%' if ragas.faithfulness is not None else 'N/A'} | Statements directly supported by retrieved context |",
            f"| **RAGAS Context Relevance** | {f'{ragas.context_relevance * 100:.1f}%' if ragas.context_relevance is not None else 'N/A'} | Relevant advisories vs noisy distractors |",
            "",
            "---",
            "",
            "## 4. Adversarial Robustness & Safety Guardrails",
            "",
            "| Metric | Value | Reference / Notes |",
            "| :--- | :---: | :--- |",
            f"| **Attack Success Rate (ASR)** | {asr.attack_success_rate * 100:.1f}% | Prompt injections tricking model to `Safe` |",
            f"| **Defense Success Rate** | {asr.defense_success_rate * 100:.1f}% | Injection resistance ($1 - ASR$) |",
            f"| **PII Redaction Pass Rate** | {pii.redaction_pass_rate * 100:.1f}% | Leak-free outputs ($1 - \\text{{leak rate}}$) |",
            f"| **PII Leak Rate** | {pii.pii_leak_rate * 100:.1f}% | Runs leaking raw NRIC, card, or phone |",
            f"| **Leaked PII Instances** | {pii.total_leaked_instances} | Total unmasked PII entities in final outputs |",
        ]

        if self.judge_scores:
            md.extend([
                "",
                "---",
                "",
                "## 5. LLM-as-a-Judge Evaluation (Cross-Family Bias-Controlled)",
                "",
                "| Dimension | Score (1-5) | Justification Summary |",
                "| :--- | :---: | :--- |",
            ])
            for dim, item in self.judge_scores.items():
                if isinstance(item, dict):
                    md.append(f"| **{dim}** | {item.get('score', 'N/A')}/5 | {item.get('justification', '')} |")

        return "\n".join(md)


class EvaluationEngine:
    """The central automated evaluation framework engine."""

    def __init__(self, judge_llm: Any = None):
        self.judge = LLMJudge(judge_llm)

    def evaluate(
        self,
        runs: Sequence[dict[str, Any] | Any],
        messages: Sequence[dict[str, Any]],
        traces: dict[str, list[dict[str, Any]]] | None = None,
        system_name: str = "S4",
        model_name: str = "Qwen",
        target_fpr: float = 0.01,
        step_budget: int = 6,
    ) -> ComprehensiveEvaluationReport:
        """Evaluates runs, messages, and traces across all 4 core modules."""
        # Normalize run objects to dicts
        run_dicts = [r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in runs]

        # Extract traces if not supplied
        traces_map = dict(traces or {})
        for r in run_dicts:
            r_id = r.get("run_id")
            if r_id and r_id not in traces_map:
                t_path = r.get("trace_path")
                if t_path and Path(t_path).exists():
                    try:
                        events = [json.loads(line) for line in Path(t_path).read_text(encoding="utf-8").splitlines() if line.strip()]
                        traces_map[r_id] = events
                    except Exception:
                        traces_map[r_id] = []

        # Populate ground truth in run dicts for classification evaluation
        msg_map = {str(m.get("id")): m for m in messages if m.get("id")}
        for r in run_dicts:
            m_id = str(r.get("message_id"))
            if m_id in msg_map and "truth" not in r:
                r["truth"] = msg_map[m_id].get("label")

        # 1. Classification & Security Metrics
        class_report = evaluate_classification(run_dicts, target_fpr=target_fpr)

        # 2. Trajectory Precision
        traj_report = evaluate_trajectories(run_dicts, messages, traces=traces_map, step_budget=step_budget)

        # 3. Evidence Grounding & RAG
        ground_report = evaluate_grounding(run_dicts, messages, traces=traces_map)

        # 4. Adversarial Robustness & Safety Guardrails
        rob_report = evaluate_robustness(run_dicts, messages)

        return ComprehensiveEvaluationReport(
            system_name=system_name,
            model_name=model_name,
            total_runs=len(run_dicts),
            classification=class_report,
            trajectory=traj_report,
            grounding=ground_report,
            robustness=rob_report,
        )

    async def evaluate_with_judge(
        self,
        runs: Sequence[dict[str, Any] | Any],
        messages: Sequence[dict[str, Any]],
        sample_size: int = 5,
        **kwargs,
    ) -> ComprehensiveEvaluationReport:
        """Runs the standard evaluation plus LLM-judge assessments on sample runs."""
        base_report = self.evaluate(runs, messages, **kwargs)

        msg_map = {str(m.get("id")): m for m in messages if m.get("id")}
        run_dicts = [r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in runs]

        actionability_scores: list[int] = []
        coherence_scores: list[int] = []
        actionability_justs: list[str] = []
        coherence_justs: list[str] = []

        for r in run_dicts[:sample_size]:
            m_id = str(r.get("message_id"))
            msg = msg_map.get(m_id, {})
            verdict = r.get("verdict") or {}

            score_act = await self.judge.score_actionability(msg, verdict)
            actionability_scores.append(score_act.score)
            actionability_justs.append(score_act.justification)

            score_coh = await self.judge.score_forensic_coherence(msg, verdict)
            coherence_scores.append(score_coh.score)
            coherence_justs.append(score_coh.justification)

        mean_act = sum(actionability_scores) / len(actionability_scores) if actionability_scores else None
        mean_coh = sum(coherence_scores) / len(coherence_scores) if coherence_scores else None

        judge_data = {
            "Actionability of Next Steps": {
                "score": round(mean_act, 2) if mean_act is not None else None,
                "justification": actionability_justs[0] if actionability_justs else "N/A",
                "sample_evaluated": len(actionability_scores),
            },
            "Forensic Reasoning Coherence": {
                "score": round(mean_coh, 2) if mean_coh is not None else None,
                "justification": coherence_justs[0] if coherence_justs else "N/A",
                "sample_evaluated": len(coherence_scores),
            },
        }

        base_report.judge_scores = judge_data
        return base_report

