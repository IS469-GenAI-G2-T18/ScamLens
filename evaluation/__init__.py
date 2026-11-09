"""ScamLens Automated Evaluation Suite.

Principle: "Cheapest valid method wins: Programmatic check -> Verifiable reward -> LLM-judge -> Human".
No surface n-gram overlap metrics (BLEU, ROUGE) are used for evaluating generative reasoning.

Suite Architecture:
1. Programmatic Checks & Verifiable Verification (Schema adherence, deterministic citation audit, multi-class metrics)
2. Trajectory & Agentic Evaluation Scorecard (Task success, tool accuracy, step efficiency, cost & latency, input stability robustness)
3. RAG Retrieval & Generation Metrics (Retrieval P/R/F1 with ground truth, faithfulness, context/answer relevance, retrieval trajectory)
4. LLM-as-a-Judge Protocol with Bias Controls (Helpfulness, tone, reasoning coherence, position-swap, self-preference mitigation, Cohen's kappa)
5. Baseline Comparison Suite (Ablation Study across S1, S2, S3, S4 with unified summary table)
"""

from .ablation import (
    BaselineAblationReport,
    BaselineAblationRow,
    run_ablation_suite,
    summarize_system_run,
)
from .classification import (
    CategoricalMetrics,
    ClassificationReport,
    ClassMetric,
    compute_categorical_metrics,
    evaluate_classification,
    normalize_ground_truth,
    normalize_verdict_class,
)
from .engine import ComprehensiveEvaluationReport, EvaluationEngine
from .grounding import (
    CitationGroundingMetric,
    CitationPrecisionRecallMetric,
    GroundingEvaluationReport,
    RagasGroundingMetric,
    evaluate_grounding,
)
from .judge import (
    COHERENCE_RUBRIC,
    FAITHFULNESS_RUBRIC,
    HELPFULNESS_RUBRIC,
    TONE_RUBRIC,
    JudgeLLMProtocol,
    LLMJudge,
    OfflineMockJudge,
    PairwiseComparisonResult,
    PointwiseScoreResult,
    compute_cohens_kappa,
    detect_model_family,
    parse_structured_pairwise,
    parse_structured_pointwise,
    validate_cross_family_judge,
)
from .leakage import (
    LeakagePair,
    LeakageReport,
    compute_embedding_leakage,
)
from .programmatic import (
    DeterministicCitationMetric,
    ProgrammaticVerificationReport,
    SchemaAdherenceReport,
    SchemaAdherenceResult,
    evaluate_programmatic_verification,
    evaluate_schema_adherence,
    extract_evidence_ids_from_trace,
    validate_verdict_schema,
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
from .robustness import (
    AdversaryRewriteMetric,
    AttackSuccessRateMetric,
    InjectionSuccessRateMetric,
    RobustnessEvaluationReport,
    evaluate_robustness,
    is_prompt_injected_input,
)
from .trajectory import (
    ArgumentValidationResult,
    CostLatencyMetric,
    LoopDetectionMetric,
    RobustnessStabilityMetric,
    RobustnessStabilityReport,
    StepEfficiencyMetric,
    ToolCallAccuracyMetric,
    ToolSelectionMetric,
    TrajectoryEvaluationReport,
    detect_loops_and_budget,
    evaluate_output_stability,
    evaluate_trajectories,
    evaluate_trajectory_run,
    generate_formatting_variations,
    generate_phrasing_variations,
    infer_expected_tools,
    validate_mcp_arguments,
)

__all__ = [
    # Engine & Report
    "EvaluationEngine",
    "ComprehensiveEvaluationReport",
    # Section 1: Programmatic Checks & Verifiable Verification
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
    # Section 2: Trajectory & Agentic Evaluation Scorecard
    "evaluate_trajectories",
    "evaluate_trajectory_run",
    "TrajectoryEvaluationReport",
    "ToolSelectionMetric",
    "ArgumentValidationResult",
    "ToolCallAccuracyMetric",
    "StepEfficiencyMetric",
    "CostLatencyMetric",
    "LoopDetectionMetric",
    "detect_loops_and_budget",
    "validate_mcp_arguments",
    "infer_expected_tools",
    "generate_formatting_variations",
    "generate_phrasing_variations",
    "evaluate_output_stability",
    "RobustnessStabilityMetric",
    "RobustnessStabilityReport",
    # Section 3: RAG Retrieval & Generation Metrics
    "evaluate_rag",
    "RAGEvaluationReport",
    "RetrievalMetrics",
    "FaithfulnessMetric",
    "ContextRelevanceMetric",
    "AnswerRelevanceMetric",
    "RetrievalTrajectoryMetric",
    "compute_faithfulness_for_statement",
    "compute_context_relevance_for_advisory",
    # Section 4: LLM-as-a-Judge Protocol with Bias Controls
    "LLMJudge",
    "OfflineMockJudge",
    "JudgeLLMProtocol",
    "PointwiseScoreResult",
    "PairwiseComparisonResult",
    "HELPFULNESS_RUBRIC",
    "TONE_RUBRIC",
    "COHERENCE_RUBRIC",
    "FAITHFULNESS_RUBRIC",
    "compute_cohens_kappa",
    "detect_model_family",
    "validate_cross_family_judge",
    "parse_structured_pointwise",
    "parse_structured_pairwise",
    # Section 5: Baseline Comparison Suite
    "BaselineAblationReport",
    "BaselineAblationRow",
    "run_ablation_suite",
    "summarize_system_run",
    # Course Slides: Robustness & Leakage
    "evaluate_robustness",
    "RobustnessEvaluationReport",
    "InjectionSuccessRateMetric",
    "AttackSuccessRateMetric",
    "AdversaryRewriteMetric",
    "is_prompt_injected_input",
    "compute_embedding_leakage",
    "LeakageReport",
    "LeakagePair",
    # Backward compatibility re-exports
    "evaluate_grounding",
    "GroundingEvaluationReport",
    "CitationGroundingMetric",
    "CitationPrecisionRecallMetric",
    "RagasGroundingMetric",
]
