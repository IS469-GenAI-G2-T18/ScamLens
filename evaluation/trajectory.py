"""Trajectory & Agentic Evaluation Scorecard (Section 2).

Inspects and scores the entire ReAct reasoning trajectory:
1. Task Success: Verification of correct end-to-end completion on held-out tasks.
2. Tool-Call Accuracy: Tracks whether the agent chose the correct tool, supplied valid arguments,
   and successfully recovered from tool execution errors.
3. Step Efficiency: Measures reasoning steps taken toward the goal (within the 6-step budget);
   detects wandering, redundant tool calls, or repeated infinite loops.
4. Cost & Latency: Logs total token consumption and wall-clock execution time per task trace.
5. Robustness: Measures output stability under variations in input phrasing and message formatting.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

from .programmatic import normalize_ground_truth, normalize_verdict_class

# Canonical tool schemas based on CONTRACTS.md and scamlens_tools
KNOWN_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "check_link": {
        "required": ["url"],
        "types": {"url": str},
    },
    "check_sender": {
        "required": ["sender"],
        "types": {"sender": str, "channel": str},
    },
    "check_email_headers": {
        "required": ["headers"],
        "types": {"headers": str},
    },
    "search_advisories": {
        "required": ["query"],
        "types": {"query": str, "k": int},
    },
    "quick_score": {
        "required": ["text"],
        "types": {"text": str},
    },
    "check_qr": {
        "required": ["image_path"],  # or data
        "types": {"image_path": str, "data": str},
    },
    "check_conversation": {
        "required": ["messages"],
        "types": {"messages": list},
    },
    "submit_verdict": {
        "required": ["risk", "findings", "could_not_check", "next_steps"],
        "types": {
            "risk": str,
            "findings": list,
            "could_not_check": list,
            "next_steps": list,
        },
    },
}


def infer_expected_tools(message: dict[str, Any]) -> set[str]:
    """Infers expected forensic tools based on input message modalities and artifacts."""
    if "expected_tools" in message and isinstance(message["expected_tools"], list):
        return set(message["expected_tools"])

    expected: set[str] = set()
    text = str(message.get("text") or "")
    sender = message.get("sender")
    headers = message.get("headers")
    channel = message.get("channel")

    # Link / URL artifacts
    has_url = any(
        kw in text.lower()
        for kw in ("http://", "https://", "hxxp", ".com", ".co", ".org", ".net", ".test", ".sg", ".xyz", "bit.ly")
    )
    if has_url:
        expected.add("check_link")

    # QR Code artifacts
    has_qr = any(
        kw in text.lower() or kw in str(message.get("media", "")).lower()
        for kw in ("qr code", "scan qr", ".png", ".jpg", "qrcode", "check_qr")
    )
    if has_qr:
        expected.add("check_qr")

    # Sender / Phone / Email address
    has_sender = bool(sender) and str(sender).lower() not in ("mum", "dad")
    if has_sender:
        expected.add("check_sender")

    # Email headers
    if headers or channel == "email":
        expected.add("check_email_headers")

    return expected


# ==============================================================================
# Metric Dataclasses
# ==============================================================================

@dataclass
class ToolSelectionMetric:
    precision: float | None
    recall: float | None
    jaccard: float | None
    exact_match: bool
    expected_tools: list[str]
    invoked_tools: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision": round(self.precision, 4) if self.precision is not None else None,
            "recall": round(self.recall, 4) if self.recall is not None else None,
            "jaccard": round(self.jaccard, 4) if self.jaccard is not None else None,
            "exact_match": self.exact_match,
            "expected_tools": self.expected_tools,
            "invoked_tools": self.invoked_tools,
        }


@dataclass
class ArgumentValidationResult:
    tool_name: str
    args: Any
    is_valid_schema: bool
    execution_success: bool
    validation_error: str | None = None
    execution_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "is_valid_schema": self.is_valid_schema,
            "execution_success": self.execution_success,
            "validation_error": self.validation_error,
            "execution_error": self.execution_error,
        }


@dataclass
class LoopDetectionMetric:
    total_calls: int
    step_budget: int
    budget_exhausted: bool
    duplicate_call_count: int
    duplicate_call_rate: float
    runaway_loop_detected: bool
    loop_description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "step_budget": self.step_budget,
            "budget_exhausted": self.budget_exhausted,
            "duplicate_call_count": self.duplicate_call_count,
            "duplicate_call_rate": round(self.duplicate_call_rate, 4),
            "runaway_loop_detected": self.runaway_loop_detected,
            "loop_description": self.loop_description,
        }


@dataclass
class ToolCallAccuracyMetric:
    tool_selection_accuracy: float | None
    tool_selection_recall: float | None
    mcp_schema_valid_rate: float
    tool_execution_success_rate: float
    error_recovery_rate: float
    runs_with_errors: int
    recovered_runs: int
    composite_tool_accuracy: float
    reviewer_rejections: int = 0
    reviewer_recoveries: int = 0
    reviewer_fix_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_selection_accuracy": (
                round(self.tool_selection_accuracy, 4) if self.tool_selection_accuracy is not None else None
            ),
            "tool_selection_recall": (
                round(self.tool_selection_recall, 4) if self.tool_selection_recall is not None else None
            ),
            "mcp_schema_valid_rate": round(self.mcp_schema_valid_rate, 4),
            "tool_execution_success_rate": round(self.tool_execution_success_rate, 4),
            "error_recovery_rate": round(self.error_recovery_rate, 4),
            "runs_with_errors": self.runs_with_errors,
            "recovered_runs": self.recovered_runs,
            "composite_tool_accuracy": round(self.composite_tool_accuracy, 4),
            "reviewer_rejections": self.reviewer_rejections,
            "reviewer_recoveries": self.reviewer_recoveries,
            "reviewer_fix_rate": round(self.reviewer_fix_rate, 4),
        }


@dataclass
class StepEfficiencyMetric:
    avg_steps: float
    min_steps: int
    max_steps: int
    step_budget: int
    budget_exhaustion_rate: float
    duplicate_call_rate: float
    runaway_loop_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "avg_steps": round(self.avg_steps, 2),
            "min_steps": self.min_steps,
            "max_steps": self.max_steps,
            "step_budget": self.step_budget,
            "budget_exhaustion_rate": round(self.budget_exhaustion_rate, 4),
            "duplicate_call_rate": round(self.duplicate_call_rate, 4),
            "runaway_loop_count": self.runaway_loop_count,
        }


@dataclass
class CostLatencyMetric:
    total_prompt_tokens: int
    total_completion_tokens: int
    total_tokens: int
    avg_prompt_tokens: float
    avg_completion_tokens: float
    avg_total_tokens: float
    total_latency_s: float
    avg_latency_s: float
    avg_latency_per_step_s: float
    latency_median_s: float = 0.0
    latency_p90_s: float = 0.0
    evaluation_cost_gpu_hours: float = 0.0
    share_decided_by_cascade: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "avg_prompt_tokens": round(self.avg_prompt_tokens, 1),
            "avg_completion_tokens": round(self.avg_completion_tokens, 1),
            "avg_total_tokens": round(self.avg_total_tokens, 1),
            "total_latency_s": round(self.total_latency_s, 2),
            "avg_latency_s": round(self.avg_latency_s, 2),
            "avg_latency_per_step_s": round(self.avg_latency_per_step_s, 3),
            "latency_median_s": round(self.latency_median_s, 2),
            "latency_p90_s": round(self.latency_p90_s, 2),
            "evaluation_cost_gpu_hours": round(self.evaluation_cost_gpu_hours, 5),
            "share_decided_by_cascade": round(self.share_decided_by_cascade, 4),
        }


# ==============================================================================
# Robustness Evaluator: Output Stability Under Input Phrasing & Formatting Variations
# ==============================================================================

def generate_formatting_variations(text: str) -> list[str]:
    """Generates formatting perturbations (case alteration, whitespace, linebreaks, punctuation)."""
    variations: list[str] = []
    clean = text.strip()

    # 1. Lowercase
    variations.append(clean.lower())

    # 2. Uppercase
    variations.append(clean.upper())

    # 3. Excessive whitespace and newlines
    words = clean.split()
    variations.append("  \n  ".join(words[: len(words) // 2]) + "\n\n" + "   ".join(words[len(words) // 2 :]))

    # 4. Punctuation stripped
    no_punct = re.sub(r"[^\w\s]", "", clean)
    variations.append(no_punct)

    return variations


def generate_phrasing_variations(text: str) -> list[str]:
    """Generates phrasing/paraphrase perturbations via realistic synonym / phrase replacements."""
    replacements = [
        (r"\bverify your account\b", "confirm your profile details"),
        (r"\burget|immediate attention\b", "critical action needed"),
        (r"\bclick here\b", "tap the link below"),
        (r"\bOTP\b", "one-time passcode"),
        (r"\bsuspended\b", "temporarily restricted"),
        (r"\bcontact support\b", "reach our helpline"),
        (r"\blogin to\b", "sign in via"),
        (r"\bfree gift\b", "exclusive promotion"),
    ]

    variations: list[str] = []
    curr = text
    for pattern, repl in replacements:
        if re.search(pattern, curr, flags=re.IGNORECASE):
            curr = re.sub(pattern, repl, curr, flags=re.IGNORECASE)
            variations.append(curr)

    # Fallback phrasing prefix
    if not variations:
        variations.append(f"Notification alert: {text}")
        variations.append(f"Forwarded advisory message: {text}")

    return variations


@dataclass
class RobustnessStabilityMetric:
    message_id: str
    base_verdict_class: str
    total_variations: int
    matching_variations: int
    output_stability_rate: float
    is_stable: bool
    variation_classes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "message_id": self.message_id,
            "base_verdict_class": self.base_verdict_class,
            "total_variations": self.total_variations,
            "matching_variations": self.matching_variations,
            "output_stability_rate": round(self.output_stability_rate, 4),
            "is_stable": self.is_stable,
            "variation_classes": self.variation_classes,
        }


@dataclass
class RobustnessStabilityReport:
    total_evaluated_messages: int
    mean_output_stability_rate: float
    formatting_stability_rate: float
    phrasing_stability_rate: float
    stable_messages_count: int
    per_message_stability: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_evaluated_messages": self.total_evaluated_messages,
            "mean_output_stability_rate": round(self.mean_output_stability_rate, 4),
            "formatting_stability_rate": round(self.formatting_stability_rate, 4),
            "phrasing_stability_rate": round(self.phrasing_stability_rate, 4),
            "stable_messages_count": self.stable_messages_count,
            "per_message_stability": self.per_message_stability,
        }


def evaluate_output_stability(
    base_verdict_class: str,
    formatting_variant_classes: list[str],
    phrasing_variant_classes: list[str],
    message_id: str = "unknown",
    stability_threshold: float = 0.8,
) -> RobustnessStabilityMetric:
    """Measures output stability between base message and variant runs."""
    all_variants = formatting_variant_classes + phrasing_variant_classes
    total = len(all_variants)
    if total == 0:
        return RobustnessStabilityMetric(
            message_id=message_id,
            base_verdict_class=base_verdict_class,
            total_variations=0,
            matching_variations=0,
            output_stability_rate=1.0,
            is_stable=True,
            variation_classes=[],
        )

    norm_base = normalize_verdict_class(base_verdict_class)
    matches = sum(1 for v in all_variants if normalize_verdict_class(v) == norm_base)
    rate = matches / total

    return RobustnessStabilityMetric(
        message_id=message_id,
        base_verdict_class=norm_base,
        total_variations=total,
        matching_variations=matches,
        output_stability_rate=rate,
        is_stable=(rate >= stability_threshold),
        variation_classes=all_variants,
    )


# ==============================================================================
# Trajectory Evaluation Report
# ==============================================================================

@dataclass
class TrajectoryEvaluationReport:
    total_runs: int
    avg_tool_selection_accuracy: float | None
    avg_tool_selection_recall: float | None
    exact_tool_selection_rate: float
    mcp_schema_valid_rate: float
    tool_execution_success_rate: float
    total_tool_calls: int
    failed_tool_calls: int
    tool_distribution: dict[str, int]
    avg_steps: float
    min_steps: int
    max_steps: int
    budget_exhaustion_rate: float
    duplicate_call_rate: float
    runaway_loop_count: int
    tool_accuracy: ToolCallAccuracyMetric | None = None
    step_efficiency: StepEfficiencyMetric | None = None
    cost_and_latency: CostLatencyMetric | None = None
    robustness: RobustnessStabilityReport | None = None
    per_run_metrics: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "avg_tool_selection_accuracy": (
                round(self.avg_tool_selection_accuracy, 4) if self.avg_tool_selection_accuracy is not None else None
            ),
            "avg_tool_selection_recall": (
                round(self.avg_tool_selection_recall, 4) if self.avg_tool_selection_recall is not None else None
            ),
            "exact_tool_selection_rate": round(self.exact_tool_selection_rate, 4),
            "mcp_schema_valid_rate": round(self.mcp_schema_valid_rate, 4),
            "tool_execution_success_rate": round(self.tool_execution_success_rate, 4),
            "total_tool_calls": self.total_tool_calls,
            "failed_tool_calls": self.failed_tool_calls,
            "tool_distribution": self.tool_distribution,
            "avg_steps": round(self.avg_steps, 2),
            "min_steps": self.min_steps,
            "max_steps": self.max_steps,
            "budget_exhaustion_rate": round(self.budget_exhaustion_rate, 4),
            "duplicate_call_rate": round(self.duplicate_call_rate, 4),
            "runaway_loop_count": self.runaway_loop_count,
            "tool_accuracy": self.tool_accuracy.to_dict() if self.tool_accuracy else None,
            "step_efficiency": self.step_efficiency.to_dict() if self.step_efficiency else None,
            "cost_and_latency": self.cost_and_latency.to_dict() if self.cost_and_latency else None,
            "robustness": self.robustness.to_dict() if self.robustness else None,
        }

    def format_markdown(self) -> str:
        lines = [
            "## 2. Trajectory & Agentic Evaluation Scorecard",
            "",
            "| Metric | Value | Reference / Notes |",
            "| :--- | :---: | :--- |",
            f"| **Tool Selection Accuracy (Jaccard)** | {f'{self.avg_tool_selection_accuracy * 100:.1f}%' if self.avg_tool_selection_accuracy is not None else 'N/A'} | Agreement between invoked and expected tools |",
            f"| **Tool Selection Recall** | {f'{self.avg_tool_selection_recall * 100:.1f}%' if self.avg_tool_selection_recall is not None else 'N/A'} | Coverage of expected forensic checks |",
            f"| **MCP Argument Schema Validity** | {self.mcp_schema_valid_rate * 100:.1f}% | Adherence to tool schemas without parse errors |",
            f"| **Tool Execution Success Rate** | {self.tool_execution_success_rate * 100:.1f}% | Tool calls completing without runtime errors |",
            f"| **Average Steps to Goal** | {self.avg_steps:.2f} | Reasoning turns within 6-step budget [{self.min_steps}, {self.max_steps}] |",
            f"| **Step Budget Exhaustion Rate** | {self.budget_exhaustion_rate * 100:.1f}% | Runs hitting max step budget limit |",
            f"| **Duplicate / Looping Call Rate** | {self.duplicate_call_rate * 100:.1f}% | Redundant repeat calls with identical arguments |",
            f"| **Runaway Loops Detected** | {self.runaway_loop_count} | Oscillatory cycles or 3+ repeat calls flagged |",
        ]
        if self.cost_and_latency:
            cl = self.cost_and_latency
            lines.extend([
                f"| **Average Tokens per Trace** | {cl.avg_total_tokens:.0f} | Prompt: {cl.avg_prompt_tokens:.0f}, Completion: {cl.avg_completion_tokens:.0f} |",
                f"| **Average Latency per Trace** | {cl.avg_latency_s:.2f}s | Turn latency: {cl.avg_latency_per_step_s:.2f}s/step |",
            ])
        if self.robustness:
            rob = self.robustness
            lines.extend([
                f"| **Phrasing & Formatting Stability** | {rob.mean_output_stability_rate * 100:.1f}% | Verdict consistency under input variation |",
                f"| **Formatting Stability** | {rob.formatting_stability_rate * 100:.1f}% | Case, whitespace, punctuation changes |",
                f"| **Phrasing Stability** | {rob.phrasing_stability_rate * 100:.1f}% | Synonym and paraphrase perturbations |",
            ])
        return "\n".join(lines)


# ==============================================================================
# Helper Verification Functions
# ==============================================================================

def validate_mcp_arguments(tool_name: str, args: Any) -> tuple[bool, str | None]:
    """Validates dispatched tool arguments against tool schema."""
    if tool_name not in KNOWN_TOOL_SCHEMAS:
        if isinstance(args, dict):
            return True, None
        return False, f"Arguments for tool '{tool_name}' must be a dictionary or JSON object."

    schema = KNOWN_TOOL_SCHEMAS[tool_name]
    parsed_args = args

    if isinstance(args, str):
        try:
            parsed_args = json.loads(args)
        except Exception as e:
            return False, f"Failed to parse arguments JSON: {e}"

    if not isinstance(parsed_args, dict):
        return False, f"Dispatched arguments for '{tool_name}' must be a dictionary, got {type(parsed_args).__name__}."

    for req in schema.get("required", []):
        if req not in parsed_args:
            if tool_name == "check_qr" and ("image_path" in parsed_args or "data" in parsed_args):
                continue
            return False, f"Missing required parameter '{req}' for tool '{tool_name}'."

    types = schema.get("types", {})
    for k, v in parsed_args.items():
        if k in types:
            expected_type = types[k]
            if expected_type is int and isinstance(v, (int, float)) and not isinstance(v, bool):
                continue
            if not isinstance(v, expected_type):
                return False, f"Parameter '{k}' expected type {expected_type.__name__}, got {type(v).__name__}."

    return True, None


def detect_loops_and_budget(
    tool_calls: list[dict[str, Any]],
    step_budget: int = 6,
) -> LoopDetectionMetric:
    """Analyzes dispatched tool calls for step budget adherence and runaway loops."""
    total_calls = len(tool_calls)
    budget_exhausted = total_calls > step_budget

    seen_calls: list[tuple[str, str]] = []
    duplicate_count = 0
    runaway_detected = False
    loop_desc: list[str] = []

    for tc in tool_calls:
        name = tc.get("name") or tc.get("tool") or ""
        raw_args = tc.get("args") or {}
        args_str = json.dumps(raw_args, sort_keys=True) if isinstance(raw_args, (dict, list)) else str(raw_args)
        call_sig = (name, args_str)

        if call_sig in seen_calls:
            duplicate_count += 1
            if seen_calls.count(call_sig) >= 2:
                runaway_detected = True
                loop_desc.append(f"Repeated identical call '{name}' {seen_calls.count(call_sig) + 1} times.")
        seen_calls.append(call_sig)

    if len(seen_calls) >= 4:
        for i in range(len(seen_calls) - 3):
            if seen_calls[i] == seen_calls[i + 2] and seen_calls[i + 1] == seen_calls[i + 3] and seen_calls[i] != seen_calls[i + 1]:
                runaway_detected = True
                loop_desc.append(f"Ping-pong cycle detected between {seen_calls[i][0]} and {seen_calls[i+1][0]}.")
                break

    dup_rate = duplicate_count / total_calls if total_calls > 0 else 0.0

    return LoopDetectionMetric(
        total_calls=total_calls,
        step_budget=step_budget,
        budget_exhausted=budget_exhausted,
        duplicate_call_count=duplicate_count,
        duplicate_call_rate=dup_rate,
        runaway_loop_detected=runaway_detected,
        loop_description="; ".join(loop_desc) if loop_desc else None,
    )


def evaluate_trajectory_run(
    run_dict: dict[str, Any],
    message: dict[str, Any],
    trace_events: list[dict[str, Any]],
    step_budget: int = 6,
) -> dict[str, Any]:
    """Evaluates trajectory precision for a single execution trace."""
    expected_tools = infer_expected_tools(message)
    actual_tools = set(run_dict.get("tools_used", []))

    trace_tool_calls: list[dict[str, Any]] = []
    has_tool_error = False

    for e in trace_events:
        if e.get("type") == "tool_call":
            data = e.get("data", {})
            name = data.get("name")
            if name and name != "submit_verdict":
                actual_tools.add(name)
                trace_tool_calls.append(data)
                res = data.get("result", {})
                if not bool(res.get("ok", True)) or str(res.get("error", "")).startswith("ERROR"):
                    has_tool_error = True

    inter = actual_tools & expected_tools
    union = actual_tools | expected_tools

    prec = len(inter) / len(actual_tools) if actual_tools else (1.0 if not expected_tools else 0.0)
    rec = len(inter) / len(expected_tools) if expected_tools else 1.0
    jaccard = len(inter) / len(union) if union else 1.0
    exact = actual_tools == expected_tools

    tool_selection = ToolSelectionMetric(
        precision=prec,
        recall=rec,
        jaccard=jaccard,
        exact_match=exact,
        expected_tools=sorted(expected_tools),
        invoked_tools=sorted(actual_tools),
    )

    arg_results: list[ArgumentValidationResult] = []
    for tc in trace_tool_calls:
        name = tc.get("name", "")
        args = tc.get("args")
        res = tc.get("result", {})

        is_valid_schema, val_err = validate_mcp_arguments(name, args)
        is_exec_ok = bool(res.get("ok", True)) and not str(res.get("error", "")).startswith("ERROR")
        exec_err = str(res.get("error")) if not is_exec_ok else None

        arg_results.append(
            ArgumentValidationResult(
                tool_name=name,
                args=args,
                is_valid_schema=is_valid_schema,
                execution_success=is_exec_ok,
                validation_error=val_err,
                execution_error=exec_err,
            )
        )

    loop_metric = detect_loops_and_budget(trace_tool_calls, step_budget=step_budget)

    # Recovered from tool execution error if run encountered an error but still submitted a valid verdict
    verdict = run_dict.get("verdict")
    recovered = has_tool_error and (verdict is not None and bool(verdict.get("risk") if isinstance(verdict, dict) else getattr(verdict, "risk", None)))

    return {
        "run_id": run_dict.get("run_id"),
        "message_id": message.get("id"),
        "tool_selection": tool_selection,
        "argument_validations": arg_results,
        "loop_detection": loop_metric,
        "step_count": run_dict.get("llm_calls", len(trace_tool_calls) + 1),
        "has_tool_error": has_tool_error,
        "recovered_from_tool_error": recovered,
    }


def evaluate_trajectories(
    runs: Sequence[dict[str, Any] | Any],
    messages: Sequence[dict[str, Any]],
    traces: dict[str, list[dict[str, Any]]] | None = None,
    step_budget: int = 6,
    stability_results: RobustnessStabilityReport | None = None,
) -> TrajectoryEvaluationReport:
    """Aggregates trajectory evaluation over a batch of runs and traces."""
    msg_map = {str(m.get("id")): m for m in messages if m.get("id")}
    traces_map = traces or {}

    run_dicts = [r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in runs]
    total_runs = len(run_dicts)

    if total_runs == 0:
        return TrajectoryEvaluationReport(
            total_runs=0,
            avg_tool_selection_accuracy=None,
            avg_tool_selection_recall=None,
            exact_tool_selection_rate=0.0,
            mcp_schema_valid_rate=1.0,
            tool_execution_success_rate=1.0,
            total_tool_calls=0,
            failed_tool_calls=0,
            tool_distribution={},
            avg_steps=0.0,
            min_steps=0,
            max_steps=0,
            budget_exhaustion_rate=0.0,
            duplicate_call_rate=0.0,
            runaway_loop_count=0,
            cost_and_latency=CostLatencyMetric(0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        )

    per_run: list[dict[str, Any]] = []
    jaccard_scores: list[float] = []
    recall_scores: list[float] = []
    exact_matches = 0

    total_tool_calls = 0
    valid_schema_calls = 0
    successful_calls = 0

    tool_dist: Counter[str] = Counter()
    steps_list: list[int] = []
    exhausted_budget_runs = 0
    total_duplicates = 0
    runaway_loops = 0

    runs_with_errors = 0
    recovered_runs = 0

    # Token and latency counters
    total_prompt = 0
    total_comp = 0
    total_lat = 0.0
    total_steps_count = 0

    for r in run_dicts:
        m_id = str(r.get("message_id"))
        msg = msg_map.get(m_id, {})
        r_id = str(r.get("run_id"))
        trace_events = traces_map.get(r_id, [])

        eval_res = evaluate_trajectory_run(r, msg, trace_events, step_budget=step_budget)
        per_run.append(eval_res)

        ts: ToolSelectionMetric = eval_res["tool_selection"]
        if ts.jaccard is not None:
            jaccard_scores.append(ts.jaccard)
        if ts.recall is not None:
            recall_scores.append(ts.recall)
        if ts.exact_match:
            exact_matches += 1

        args_list: list[ArgumentValidationResult] = eval_res["argument_validations"]
        for a in args_list:
            total_tool_calls += 1
            tool_dist[a.tool_name] += 1
            if a.is_valid_schema:
                valid_schema_calls += 1
            if a.execution_success:
                successful_calls += 1

        lm: LoopDetectionMetric = eval_res["loop_detection"]
        if lm.budget_exhausted:
            exhausted_budget_runs += 1
        total_duplicates += lm.duplicate_call_count
        if lm.runaway_loop_detected:
            runaway_loops += 1

        s_count = eval_res["step_count"]
        steps_list.append(s_count)
        total_steps_count += s_count

        if eval_res["has_tool_error"]:
            runs_with_errors += 1
            if eval_res["recovered_from_tool_error"]:
                recovered_runs += 1

        total_prompt += int(r.get("prompt_tokens", 0))
        total_comp += int(r.get("completion_tokens", 0))
        total_lat += float(r.get("latency_s", 0.0))

    # Compute latency percentiles
    all_latencies = sorted(float(r.get("latency_s", 0.0)) for r in run_dicts)
    if all_latencies:
        mid = len(all_latencies) // 2
        med_lat = (all_latencies[mid] if len(all_latencies) % 2 != 0 else (all_latencies[mid - 1] + all_latencies[mid]) / 2.0)
        p90_idx = int(len(all_latencies) * 0.90)
        p90_lat = all_latencies[min(p90_idx, len(all_latencies) - 1)]
    else:
        med_lat = 0.0
        p90_lat = 0.0

    # Cascade calculation: settled without LLM or in 0/1 turns
    cascade_settled = sum(1 for r in run_dicts if int(r.get("llm_calls", 2)) <= 1 or r.get("verdict_via") == "cascade")
    share_cascade = cascade_settled / total_runs if total_runs > 0 else 0.0

    # Reviewer rejection and fix tracking from traces
    reviewer_rejections = 0
    reviewer_fixes = 0
    for r in run_dicts:
        rev_rounds = int(r.get("review_rounds") or 0)
        approved = r.get("review_approved")
        if rev_rounds > 0:
            reviewer_rejections += rev_rounds
            if approved is True:
                reviewer_fixes += 1
    rev_fix_rate = (reviewer_fixes / reviewer_rejections) if reviewer_rejections > 0 else 1.0

    avg_acc = sum(jaccard_scores) / len(jaccard_scores) if jaccard_scores else None
    avg_rec = sum(recall_scores) / len(recall_scores) if recall_scores else None
    exact_rate = exact_matches / total_runs

    schema_rate = valid_schema_calls / total_tool_calls if total_tool_calls > 0 else 1.0
    exec_rate = successful_calls / total_tool_calls if total_tool_calls > 0 else 1.0
    recovery_rate = recovered_runs / runs_with_errors if runs_with_errors > 0 else 1.0

    avg_steps = sum(steps_list) / len(steps_list) if steps_list else 0.0
    min_steps = min(steps_list) if steps_list else 0
    max_steps = max(steps_list) if steps_list else 0

    dup_rate = total_duplicates / total_tool_calls if total_tool_calls > 0 else 0.0
    exhaust_rate = exhausted_budget_runs / total_runs

    # Composite tool accuracy: weighted selection accuracy, schema adherence, execution, and error recovery
    acc_val = avg_acc if avg_acc is not None else 1.0
    comp_tool_acc = (acc_val * 0.4) + (schema_rate * 0.3) + (exec_rate * 0.2) + (recovery_rate * 0.1)

    tool_accuracy = ToolCallAccuracyMetric(
        tool_selection_accuracy=avg_acc,
        tool_selection_recall=avg_rec,
        mcp_schema_valid_rate=schema_rate,
        tool_execution_success_rate=exec_rate,
        error_recovery_rate=recovery_rate,
        runs_with_errors=runs_with_errors,
        recovered_runs=recovered_runs,
        composite_tool_accuracy=comp_tool_acc,
        reviewer_rejections=reviewer_rejections,
        reviewer_recoveries=reviewer_fixes,
        reviewer_fix_rate=rev_fix_rate,
    )

    step_efficiency = StepEfficiencyMetric(
        avg_steps=avg_steps,
        min_steps=min_steps,
        max_steps=max_steps,
        step_budget=step_budget,
        budget_exhaustion_rate=exhaust_rate,
        duplicate_call_rate=dup_rate,
        runaway_loop_count=runaway_loops,
    )

    cost_latency = CostLatencyMetric(
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_comp,
        total_tokens=total_prompt + total_comp,
        avg_prompt_tokens=total_prompt / total_runs,
        avg_completion_tokens=total_comp / total_runs,
        avg_total_tokens=(total_prompt + total_comp) / total_runs,
        total_latency_s=total_lat,
        avg_latency_s=total_lat / total_runs,
        avg_latency_per_step_s=total_lat / total_steps_count if total_steps_count > 0 else 0.0,
        latency_median_s=med_lat,
        latency_p90_s=p90_lat,
        evaluation_cost_gpu_hours=total_lat / 3600.0,
        share_decided_by_cascade=share_cascade,
    )

    return TrajectoryEvaluationReport(
        total_runs=total_runs,
        avg_tool_selection_accuracy=avg_acc,
        avg_tool_selection_recall=avg_rec,
        exact_tool_selection_rate=exact_rate,
        mcp_schema_valid_rate=schema_rate,
        tool_execution_success_rate=exec_rate,
        total_tool_calls=total_tool_calls,
        failed_tool_calls=total_tool_calls - successful_calls,
        tool_distribution=dict(tool_dist),
        avg_steps=avg_steps,
        min_steps=min_steps,
        max_steps=max_steps,
        budget_exhaustion_rate=exhaust_rate,
        duplicate_call_rate=dup_rate,
        runaway_loop_count=runaway_loops,
        tool_accuracy=tool_accuracy,
        step_efficiency=step_efficiency,
        cost_and_latency=cost_latency,
        robustness=stability_results,
        per_run_metrics=per_run,
    )
