"""Evidence Grounding & RAG Evaluation (Module 3 & Section 3).

Exposes:
- Citation grounding (Deterministic verification from Section 1)
- RAG retrieval metrics (Precision, Recall, F1 with ground truth)
- Faithfulness (Groundedness of claims)
- Context Relevance & Answer Relevance
- Retrieval Trajectory (loop detection, new evidence gain)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .programmatic import (
    DeterministicCitationMetric,
    extract_evidence_ids_from_trace,
    verify_trace_citations,
)
from .rag import (
    AnswerRelevanceMetric,
    ContextRelevanceMetric,
    FaithfulnessMetric,
    RAGEvaluationReport,
    RetrievalMetrics,
    RetrievalTrajectoryMetric,
    compute_context_relevance_for_advisory,
    compute_faithfulness_for_statement,
    evaluate_rag,
)


# Legacy report wrapper for backward compatibility with previous test_evaluation_engine.py
@dataclass
class CitationPrecisionRecallMetric:
    precision: float | None
    recall: float | None
    f1_score: float | None
    supported_citations_count: int
    total_citations_count: int
    critical_evidence_cited_count: int
    total_critical_evidence_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision": round(self.precision, 4) if self.precision is not None else None,
            "recall": round(self.recall, 4) if self.recall is not None else None,
            "f1_score": round(self.f1_score, 4) if self.f1_score is not None else None,
            "supported_citations_count": self.supported_citations_count,
            "total_citations_count": self.total_citations_count,
            "critical_evidence_cited_count": self.critical_evidence_cited_count,
            "total_critical_evidence_count": self.total_critical_evidence_count,
        }


@dataclass
class RagasGroundingMetric:
    faithfulness: float | None
    context_relevance: float | None
    total_statements_evaluated: int
    supported_statements_count: int
    advisory_retrievals_evaluated: int
    relevant_advisory_retrievals_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "faithfulness": round(self.faithfulness, 4) if self.faithfulness is not None else None,
            "context_relevance": round(self.context_relevance, 4) if self.context_relevance is not None else None,
            "total_statements_evaluated": self.total_statements_evaluated,
            "supported_statements_count": self.supported_statements_count,
            "advisory_retrievals_evaluated": self.advisory_retrievals_evaluated,
            "relevant_advisory_retrievals_count": self.relevant_advisory_retrievals_count,
        }


@dataclass
class GroundingEvaluationReport:
    total_runs: int
    citation_grounding: DeterministicCitationMetric
    citation_precision_recall: CitationPrecisionRecallMetric
    ragas_grounding: RagasGroundingMetric
    rag_report: RAGEvaluationReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "citation_grounding": self.citation_grounding.to_dict(),
            "citation_precision_recall": self.citation_precision_recall.to_dict(),
            "ragas_grounding": self.ragas_grounding.to_dict(),
            "rag_report": self.rag_report.to_dict() if self.rag_report else None,
        }


# Alias for backward compatibility
CitationGroundingMetric = DeterministicCitationMetric


def evaluate_grounding(
    runs: Sequence[dict[str, Any]],
    messages: Sequence[dict[str, Any]],
    traces: dict[str, list[dict[str, Any]]] | None = None,
) -> GroundingEvaluationReport:
    """Evaluates evidence grounding combining deterministic citation check and RAG metrics."""
    cit_metric = verify_trace_citations(runs, traces=traces)
    rag_rep = evaluate_rag(runs, messages, traces=traces)

    # precision: share of cited ids that exist; recall: share of findings whose citations all exist.
    precision = (cit_metric.valid_cited_tags / cit_metric.total_cited_tags) if cit_metric.total_cited_tags else None
    recall = cit_metric.citation_grounding_pass_rate
    cit_pr = CitationPrecisionRecallMetric(
        precision=precision,
        recall=recall,
        f1_score=(2 * precision * recall / (precision + recall)) if precision is not None and (precision + recall) else None,
        supported_citations_count=cit_metric.valid_cited_tags,
        total_citations_count=cit_metric.total_cited_tags,
        critical_evidence_cited_count=cit_metric.valid_cited_tags,
        total_critical_evidence_count=cit_metric.total_cited_tags,
    )

    ragas = RagasGroundingMetric(
        faithfulness=rag_rep.faithfulness.faithfulness_score,
        context_relevance=rag_rep.context_relevance.context_relevance_score,
        total_statements_evaluated=rag_rep.faithfulness.total_claims,
        supported_statements_count=rag_rep.faithfulness.supported_claims,
        advisory_retrievals_evaluated=rag_rep.retrieval_trajectory.total_retrieval_calls,
        relevant_advisory_retrievals_count=rag_rep.context_relevance.relevant_chunks,
    )

    return GroundingEvaluationReport(
        total_runs=len(runs),
        citation_grounding=cit_metric,
        citation_precision_recall=cit_pr,
        ragas_grounding=ragas,
        rag_report=rag_rep,
    )


__all__ = [
    "evaluate_rag",
    "evaluate_grounding",
    "RAGEvaluationReport",
    "RetrievalMetrics",
    "FaithfulnessMetric",
    "ContextRelevanceMetric",
    "AnswerRelevanceMetric",
    "RetrievalTrajectoryMetric",
    "GroundingEvaluationReport",
    "CitationGroundingMetric",
    "CitationPrecisionRecallMetric",
    "RagasGroundingMetric",
    "compute_faithfulness_for_statement",
    "compute_context_relevance_for_advisory",
    "extract_evidence_ids_from_trace",
]
