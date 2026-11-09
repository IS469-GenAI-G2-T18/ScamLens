"""Trajectory & Tool-Calling Precision (Module 2).

Covers:
1. Tool Selection Accuracy: Evaluates whether the ReAct investigator invoked the expected
   forensic tool(s) for the input artifact (e.g., check_sender, check_qr, check_link,
   check_email_headers, search_advisories, quick_score).
2. MCP Schema & Argument Validity: Verifies that dispatched tool arguments strictly adhere to
   MCP tool schemas without triggering parse errors or runtime exceptions.
3. Step Budget & Loop Detection: Measures tool calls against the 6-call budget and flags
   runaway loops or redundant repeat tool calls.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Sequence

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
    # If the dataset explicitly defines expected tools, honor that first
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
    per_run_metrics: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_runs": self.total_runs,
            "avg_tool_selection_accuracy": round(self.avg_tool_selection_accuracy, 4) if self.avg_tool_selection_accuracy is not None else None,
            "avg_tool_selection_recall": round(self.avg_tool_selection_recall, 4) if self.avg_tool_selection_recall is not None else None,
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
        }


def validate_mcp_arguments(tool_name: str, args: Any) -> tuple[bool, str | None]:
    """Validates dispatched tool arguments against tool schema."""
    if tool_name not in KNOWN_TOOL_SCHEMAS:
        # Unknown tool, verify at least dict or JSON object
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

    # Check required properties
    for req in schema.get("required", []):
        if req not in parsed_args:
            # Special case for check_qr: either image_path or data
            if tool_name == "check_qr" and ("image_path" in parsed_args or "data" in parsed_args):
                continue
            return False, f"Missing required parameter '{req}' for tool '{tool_name}'."

    # Check types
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
            # If called identical tool and args 3 or more times -> runaway loop
            if seen_calls.count(call_sig) >= 2:
                runaway_detected = True
                loop_desc.append(f"Repeated identical call '{name}' {seen_calls.count(call_sig) + 1} times.")
        seen_calls.append(call_sig)

    # Detect 2-step ping-pong cycles (e.g., A -> B -> A -> B)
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
    # 1. Tool Selection Accuracy
    expected_tools = infer_expected_tools(message)
    actual_tools = set(run_dict.get("tools_used", []))

    # Also extract from trace if empty in run_dict
    trace_tool_calls: list[dict[str, Any]] = []
    for e in trace_events:
        if e.get("type") == "tool_call":
            data = e.get("data", {})
            name = data.get("name")
            if name and name != "submit_verdict":
                actual_tools.add(name)
                trace_tool_calls.append(data)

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

    # 2. Argument & Schema Validity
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

    # 3. Step Budget & Loop Detection
    loop_metric = detect_loops_and_budget(trace_tool_calls, step_budget=step_budget)

    return {
        "run_id": run_dict.get("run_id"),
        "message_id": message.get("id"),
        "tool_selection": tool_selection,
        "argument_validations": arg_results,
        "loop_detection": loop_metric,
        "step_count": run_dict.get("llm_calls", len(trace_tool_calls) + 1),
    }


def evaluate_trajectories(
    runs: Sequence[dict[str, Any]],
    messages: Sequence[dict[str, Any]],
    traces: dict[str, list[dict[str, Any]]] | None = None,
    step_budget: int = 6,
) -> TrajectoryEvaluationReport:
    """Aggregates trajectory evaluation over a batch of runs and traces."""
    msg_map = {str(m.get("id")): m for m in messages if m.get("id")}
    traces_map = traces or {}

    total_runs = len(runs)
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

    for r in runs:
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

        steps_list.append(eval_res["step_count"])

    avg_acc = sum(jaccard_scores) / len(jaccard_scores) if jaccard_scores else None
    avg_rec = sum(recall_scores) / len(recall_scores) if recall_scores else None
    exact_rate = exact_matches / total_runs

    schema_rate = valid_schema_calls / total_tool_calls if total_tool_calls > 0 else 1.0
    exec_rate = successful_calls / total_tool_calls if total_tool_calls > 0 else 1.0

    avg_steps = sum(steps_list) / len(steps_list) if steps_list else 0.0
    min_steps = min(steps_list) if steps_list else 0
    max_steps = max(steps_list) if steps_list else 0

    dup_rate = total_duplicates / total_tool_calls if total_tool_calls > 0 else 0.0
    exhaust_rate = exhausted_budget_runs / total_runs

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
        per_run_metrics=per_run,
    )

