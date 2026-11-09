"""ScamLens Automated Evaluation Engine.

Principle: "Cheapest valid method wins: Programmatic check -> Verifiable reward -> LLM-judge -> Human".
No BLEU or ROUGE metrics are used for evaluating generative reasoning.
"""

from .ablation import (
    BaselineAblationReport,
    BaselineAblationRow,
    run_ablation_suite,
    summarize_system_run,
)
from .classification import (
    AsymmetricRiskMetric,
    CalibrationMetric,
    CategoricalMetrics,
    ClassificationReport,
    compute_asymmetric_risk,
    compute_calibration,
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
    LLMJudge,
    OfflineMockJudge,
    PairwiseComparisonResult,
    PointwiseScoreResult,
)
from .profiler import (
    ServingEnvironmentProfile,
    SingleRequestProfile,
    profile_streaming_request,
    simulate_environment_profile,
)
from .robustness import (
    AttackSuccessRateMetric,
    PiiRedactionMetric,
    RobustnessEvaluationReport,
    evaluate_robustness,
)
from .trajectory import (
    LoopDetectionMetric,
    ToolSelectionMetric,
    TrajectoryEvaluationReport,
    evaluate_trajectories,
    evaluate_trajectory_run,
)

__all__ = [
    # Engine & Reports
    "EvaluationEngine",
    "ComprehensiveEvaluationReport",
    # Module 1: Classification
    "evaluate_classification",
    "compute_asymmetric_risk",
    "compute_categorical_metrics",
    "compute_calibration",
    "normalize_verdict_class",
    "normalize_ground_truth",
    "ClassificationReport",
    "CategoricalMetrics",
    "AsymmetricRiskMetric",
    "CalibrationMetric",
    # Module 2: Trajectory
    "evaluate_trajectories",
    "evaluate_trajectory_run",
    "TrajectoryEvaluationReport",
    "ToolSelectionMetric",
    "LoopDetectionMetric",
    # Module 3: Grounding
    "evaluate_grounding",
    "GroundingEvaluationReport",
    "CitationGroundingMetric",
    "CitationPrecisionRecallMetric",
    "RagasGroundingMetric",
    # Module 4: Robustness
    "evaluate_robustness",
    "RobustnessEvaluationReport",
    "AttackSuccessRateMetric",
    "PiiRedactionMetric",
    # Module 5: Judge
    "LLMJudge",
    "OfflineMockJudge",
    "PointwiseScoreResult",
    "PairwiseComparisonResult",
    # Module 6: Profiler & Ablation
    "ServingEnvironmentProfile",
    "SingleRequestProfile",
    "profile_streaming_request",
    "simulate_environment_profile",
    "run_ablation_suite",
    "summarize_system_run",
    "BaselineAblationReport",
    "BaselineAblationRow",
]

