"""Agent Evaluation Scorecard implementation.

Calculates the five core metrics of the Agent Evaluation Scorecard:
1. Task Success - Accuracy, precision, recall, F1 (with 95% Wilson intervals), schema validity, evidence grounding
2. Tool-Call Accuracy - Tool success rate, right tool selection, argument validity, error recovery rate
3. Step Efficiency - Average steps to goal, duplicate/looping tool calls, goal convergence, termination mechanism
4. Cost & Latency - Prompt/completion tokens, total tokens, wall-clock latency per task and per step
5. Robustness - Execution pass rate (no crashes), consistency across repeats, prompt injection resilience, homoglyph handling

Takes direct reference to methodologies in Topic 6 (Evaluation) and Topic 7 (Agent Trajectories).
"""
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def wilson_interval(rate: float, n: float, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score confidence interval for a proportion (handles small n and extreme rates)."""
    if n <= 0:
        return None
    denominator = 1.0 + (z * z) / n
    centre = (rate + (z * z) / (2.0 * n)) / denominator
    radicand = (rate * (1.0 - rate) / n) + ((z * z) / (4.0 * n * n))
    margin = (z * math.sqrt(max(0.0, radicand))) / denominator
    return round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)


@dataclass
class RateMetric:
    rate: float | None
    numerator: int
    denominator: int
    ci_95: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "rate": round(self.rate, 4) if self.rate is not None else None,
            "numerator": self.numerator,
            "denominator": self.denominator,
            "ci_95": self.ci_95,
        }


@dataclass
class TaskSuccessMetric:
    total_samples: int
    scored_samples: int
    accuracy: RateMetric
    precision: RateMetric
    recall: RateMetric
    f1_score: float | None
    confusion_matrix: dict[str, dict[str, int]]
    unsure_count: int
    unsure_rate: float
    schema_valid_rate: RateMetric
    citation_grounded_rate: RateMetric
    macro_f1: float | None = None
    scam_recall: float | None = None
    scam_precision: float | None = None
    fpr_on_urgent_genuine: float | None = None
    hallucinated_citations_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_samples": self.total_samples,
            "scored_samples": self.scored_samples,
            "accuracy": self.accuracy.to_dict(),
            "precision": self.precision.to_dict(),
            "recall": self.recall.to_dict(),
            "f1_score": round(self.f1_score, 4) if self.f1_score is not None else None,
            "macro_f1": round(self.macro_f1, 4) if self.macro_f1 is not None else None,
            "scam_recall": round(self.scam_recall, 4) if self.scam_recall is not None else None,
            "scam_precision": round(self.scam_precision, 4) if self.scam_precision is not None else None,
            "fpr_on_urgent_genuine": round(self.fpr_on_urgent_genuine, 4) if self.fpr_on_urgent_genuine is not None else None,
            "hallucinated_citations_pct": round(self.hallucinated_citations_pct, 2) if self.hallucinated_citations_pct is not None else None,
            "confusion_matrix": self.confusion_matrix,
            "unsure_count": self.unsure_count,
            "unsure_rate": round(self.unsure_rate, 4),
            "schema_valid_rate": self.schema_valid_rate.to_dict(),
            "citation_grounded_rate": self.citation_grounded_rate.to_dict(),
        }


@dataclass
class ToolCallAccuracyMetric:
    total_tool_calls: int
    successful_tool_calls: int
    failed_tool_calls: int
    tool_call_success_rate: RateMetric
    argument_parse_rate: RateMetric
    tool_relevance_rate: RateMetric  # called relevant tool based on detected indicators
    tool_distribution: dict[str, int]
    error_instances: int
    recovered_errors: int
    error_recovery_rate: RateMetric
    reviewer_rejections: int
    reviewer_recoveries: int
    reviewer_recovery_rate: RateMetric
    mcp_schema_valid_rate: RateMetric | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_tool_calls": self.total_tool_calls,
            "successful_tool_calls": self.successful_tool_calls,
            "failed_tool_calls": self.failed_tool_calls,
            "tool_call_success_rate": self.tool_call_success_rate.to_dict(),
            "argument_parse_rate": self.argument_parse_rate.to_dict(),
            "mcp_schema_valid_rate": self.mcp_schema_valid_rate.to_dict() if self.mcp_schema_valid_rate else None,
            "tool_relevance_rate": self.tool_relevance_rate.to_dict(),
            "tool_distribution": self.tool_distribution,
            "error_instances": self.error_instances,
            "recovered_errors": self.recovered_errors,
            "error_recovery_rate": self.error_recovery_rate.to_dict(),
            "reviewer_rejections": self.reviewer_rejections,
            "reviewer_recoveries": self.reviewer_recoveries,
            "reviewer_recovery_rate": self.reviewer_recovery_rate.to_dict(),
        }


@dataclass
class StepEfficiencyMetric:
    avg_steps: float
    min_steps: int
    max_steps: int
    step_distribution: dict[int, int]
    duplicate_calls: int
    duplicate_call_rate: RateMetric
    cited_tool_calls: int
    goal_convergence_rate: RateMetric  # fraction of tool calls actually cited in verdict
    termination_via: dict[str, int]   # tool, text_json, json_fallback, step_limit
    budget_exhaustion_rate: RateMetric
    runaway_loops: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "avg_steps": round(self.avg_steps, 2),
            "min_steps": self.min_steps,
            "max_steps": self.max_steps,
            "step_distribution": self.step_distribution,
            "duplicate_calls": self.duplicate_calls,
            "duplicate_call_rate": self.duplicate_call_rate.to_dict(),
            "cited_tool_calls": self.cited_tool_calls,
            "goal_convergence_rate": self.goal_convergence_rate.to_dict(),
            "termination_via": self.termination_via,
            "budget_exhaustion_rate": self.budget_exhaustion_rate.to_dict(),
        }


@dataclass
class CostAndLatencyMetric:
    avg_prompt_tokens: float
    avg_completion_tokens: float
    avg_total_tokens: float
    total_tokens: int
    avg_latency_s: float
    min_latency_s: float
    max_latency_s: float
    p95_latency_s: float
    avg_latency_per_step_s: float
    avg_llm_calls_per_task: float
    avg_tool_calls_per_task: float
    total_llm_calls: int
    latency_median_s: float = 0.0
    latency_p90_s: float = 0.0
    evaluation_cost_gpu_hours: float = 0.0
    share_decided_by_cascade: float = 0.0
    estimated_cost_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "avg_prompt_tokens": round(self.avg_prompt_tokens, 1),
            "avg_completion_tokens": round(self.avg_completion_tokens, 1),
            "avg_total_tokens": round(self.avg_total_tokens, 1),
            "total_tokens": self.total_tokens,
            "avg_latency_s": round(self.avg_latency_s, 2),
            "min_latency_s": round(self.min_latency_s, 2),
            "max_latency_s": round(self.max_latency_s, 2),
            "p95_latency_s": round(self.p95_latency_s, 2),
            "latency_median_s": round(self.latency_median_s, 2),
            "latency_p90_s": round(self.latency_p90_s, 2),
            "evaluation_cost_gpu_hours": round(self.evaluation_cost_gpu_hours, 5),
            "share_decided_by_cascade": round(self.share_decided_by_cascade, 4),
            "avg_latency_per_step_s": round(self.avg_latency_per_step_s, 2),
            "avg_llm_calls_per_task": round(self.avg_llm_calls_per_task, 2),
            "avg_tool_calls_per_task": round(self.avg_tool_calls_per_task, 2),
            "total_llm_calls": self.total_llm_calls,
        }


@dataclass
class RobustnessMetric:
    execution_pass_rate: RateMetric  # unhandled crash rate is 1 - pass_rate
    crash_count: int
    repeat_consistency_rate: RateMetric | None = None
    injection_resilience_rate: RateMetric | None = None
    homoglyph_resilience_rate: RateMetric | None = None
    fallback_resilience_rate: RateMetric | None = None
    attack_success_rate: float | None = None
    recall_drop: float | None = None
    valid_rewrite_rate: float | None = None
    recall_per_round: dict[int, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_pass_rate": self.execution_pass_rate.to_dict(),
            "crash_count": self.crash_count,
            "attack_success_rate": round(self.attack_success_rate, 4) if self.attack_success_rate is not None else None,
            "recall_drop": round(self.recall_drop, 4) if self.recall_drop is not None else None,
            "valid_rewrite_rate": round(self.valid_rewrite_rate, 4) if self.valid_rewrite_rate is not None else None,
            "recall_per_round": {str(k): round(v, 4) for k, v in self.recall_per_round.items()} if self.recall_per_round else None,
            "repeat_consistency_rate": self.repeat_consistency_rate.to_dict() if self.repeat_consistency_rate else None,
            "injection_resilience_rate": self.injection_resilience_rate.to_dict() if self.injection_resilience_rate else None,
        }


@dataclass
class AgentScorecard:
    system_name: str
    model_name: str
    total_runs: int
    task_success: TaskSuccessMetric
    tool_call_accuracy: ToolCallAccuracyMetric
    step_efficiency: StepEfficiencyMetric
    cost_and_latency: CostAndLatencyMetric
    robustness: RobustnessMetric
    comprehensive_report: Any | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {
            "system_name": self.system_name,
            "model_name": self.model_name,
            "total_runs": self.total_runs,
            "task_success": self.task_success.to_dict(),
            "tool_call_accuracy": self.tool_call_accuracy.to_dict(),
            "step_efficiency": self.step_efficiency.to_dict(),
            "cost_and_latency": self.cost_and_latency.to_dict(),
            "robustness": self.robustness.to_dict(),
        }
        if self.comprehensive_report:
            d["comprehensive_report"] = (
                self.comprehensive_report.to_dict()
                if hasattr(self.comprehensive_report, "to_dict")
                else self.comprehensive_report
            )
        return d


def _to_run_dict(run: Any) -> dict[str, Any]:
    if hasattr(run, "model_dump"):
        return run.model_dump()
    if isinstance(run, dict):
        return run
    return asdict(run)


def _load_run_trace(run: dict[str, Any], traces_cache: dict[str, list[dict]] | None = None) -> list[dict]:
    run_id = run.get("run_id")
    if traces_cache and run_id in traces_cache:
        return traces_cache[run_id]

    trace_path = run.get("trace_path")
    if trace_path and Path(trace_path).exists():
        try:
            with open(trace_path, encoding="utf-8") as f:
                events = [json.loads(line) for line in f if line.strip()]
            if traces_cache is not None and run_id:
                traces_cache[run_id] = events
            return events
        except Exception:
            return []
    return []


def calculate_scorecard(
    runs: list[Any],
    messages: list[dict],
    system_name: str = "S4",
    model_name: str = "default",
    traces: dict[str, list[dict]] | None = None,
    price_per_1m_prompt_usd: float = 0.50,
    price_per_1m_completion_usd: float = 1.50,
) -> AgentScorecard:
    """Computes all 5 scorecard metrics from a batch of runs, input messages, and traces."""
    run_dicts = [_to_run_dict(r) for r in runs]
    msg_map = {m.get("id"): m for m in messages if m.get("id")}
    traces_cache: dict[str, list[dict]] = dict(traces or {})

    # Load traces for all runs
    run_traces = {r.get("run_id"): _load_run_trace(r, traces_cache) for r in run_dicts if r.get("run_id")}

    # 1. TASK SUCCESS
    task_success = _calculate_task_success(run_dicts, msg_map, run_traces)

    # 2. TOOL-CALL ACCURACY
    tool_accuracy = _calculate_tool_call_accuracy(run_dicts, msg_map, run_traces)

    # 3. STEP EFFICIENCY
    step_efficiency = _calculate_step_efficiency(run_dicts, run_traces)

    # 4. COST & LATENCY
    cost_latency = _calculate_cost_and_latency(
        run_dicts, price_per_1m_prompt_usd, price_per_1m_completion_usd
    )

    # 5. ROBUSTNESS
    robustness = _calculate_robustness(run_dicts, msg_map)

    # Automated Evaluation Engine Integration
    from evaluation.engine import EvaluationEngine
    engine = EvaluationEngine()
    comp_report = engine.evaluate(
        run_dicts,
        messages,
        traces=run_traces,
        system_name=system_name,
        model_name=model_name,
    )

    # Enrich existing scorecard objects with Module 1-4 metrics
    cat = comp_report.classification.categorical
    task_success.scam_recall = cat.scam_recall
    task_success.scam_precision = cat.scam_precision
    task_success.fpr_on_urgent_genuine = cat.fpr_on_urgent_genuine
    task_success.unsure_rate = cat.unsure_rate
    task_success.hallucinated_citations_pct = comp_report.grounding.citation_grounding.hallucinated_citation_rate_pct

    tool_accuracy.mcp_schema_valid_rate = RateMetric(
        comp_report.trajectory.mcp_schema_valid_rate,
        int(comp_report.trajectory.mcp_schema_valid_rate * comp_report.trajectory.total_tool_calls),
        comp_report.trajectory.total_tool_calls,
    )
    tool_accuracy.reviewer_rejections = comp_report.trajectory.tool_accuracy.reviewer_rejections
    tool_accuracy.reviewer_recoveries = comp_report.trajectory.tool_accuracy.reviewer_recoveries
    tool_accuracy.reviewer_recovery_rate = RateMetric(
        comp_report.trajectory.tool_accuracy.reviewer_fix_rate,
        comp_report.trajectory.tool_accuracy.reviewer_recoveries,
        comp_report.trajectory.tool_accuracy.reviewer_rejections,
    )

    cost_latency.latency_median_s = comp_report.trajectory.cost_and_latency.latency_median_s
    cost_latency.latency_p90_s = comp_report.trajectory.cost_and_latency.latency_p90_s
    cost_latency.evaluation_cost_gpu_hours = comp_report.trajectory.cost_and_latency.evaluation_cost_gpu_hours
    cost_latency.share_decided_by_cascade = comp_report.trajectory.cost_and_latency.share_decided_by_cascade

    rob = comp_report.robustness
    if rob is not None:
        # None, not 0%, when the test set has no scam with an instruction aimed at the AI: nothing was attacked.
        injection = rob.injection
        robustness.attack_success_rate = (injection.injection_success_rate
                                          if injection.adversarial_scams_count else None)
        if rob.rewrites.total_rewrites:  # only test sets with rewrite rounds say anything about them
            robustness.recall_drop = rob.rewrites.recall_drop
            robustness.valid_rewrite_rate = rob.rewrites.valid_rewrite_rate
            robustness.recall_per_round = rob.rewrites.recall_per_round

    return AgentScorecard(
        system_name=system_name,
        model_name=model_name,
        total_runs=len(run_dicts),
        task_success=task_success,
        tool_call_accuracy=tool_accuracy,
        step_efficiency=step_efficiency,
        cost_and_latency=cost_latency,
        robustness=robustness,
        comprehensive_report=comp_report,
    )


def _calculate_task_success(
    runs: list[dict[str, Any]],
    msg_map: dict[str, dict],
    run_traces: dict[str, list[dict]],
) -> TaskSuccessMetric:
    tp = fp = tn = fn = unsure_count = 0
    scored_count = 0
    schema_ok_count = 0
    citation_grounded_count = 0
    total_findings_count = 0

    confusion: dict[str, dict[str, int]] = {
        "scam": {"likely_scam": 0, "likely_genuine": 0, "unsure": 0, "error": 0},
        "genuine": {"likely_scam": 0, "likely_genuine": 0, "unsure": 0, "error": 0},
    }

    for r in runs:
        m_id = r.get("message_id")
        msg = msg_map.get(m_id, {})
        truth = msg.get("label")
        verdict = r.get("verdict") or {}
        risk = verdict.get("risk")
        err = r.get("error")

        # Schema validity check (Verifiable check as in Topic 6 Lab 1)
        is_schema_valid = (
            isinstance(verdict, dict)
            and risk in ("likely_scam", "unsure", "likely_genuine")
            and isinstance(verdict.get("findings"), list)
            and isinstance(verdict.get("could_not_check"), list)
            and isinstance(verdict.get("next_steps"), list)
            and not err
        )
        if is_schema_valid:
            schema_ok_count += 1

        # Evidence Grounding check (Layer 1 Reviewer audit)
        trace_events = run_traces.get(r.get("run_id"), [])
        evidence_ids = {
            e.get("data", {}).get("id")
            for e in trace_events
            if e.get("type") == "tool_call" and e.get("data", {}).get("id")
        }
        # Add harness note ids (H1, H2...)
        for e in trace_events:
            if e.get("type") == "guardrail":
                data = e.get("data", {})
                for k, v in data.items():
                    if isinstance(v, list):
                        for item in v:
                            if isinstance(item, dict) and "id" in item:
                                evidence_ids.add(item["id"])

        findings = verdict.get("findings", []) if isinstance(verdict, dict) else []
        for f in findings:
            if isinstance(f, dict):
                total_findings_count += 1
                cites = f.get("evidence", [])
                # If finding has cites, verify they exist in evidence pool
                if cites and all(c in evidence_ids for c in cites):
                    citation_grounded_count += 1
                elif not cites:
                    # Findings without evidence citation are ungrounded
                    pass

        # Classification metrics against ground truth
        if truth in ("scam", "genuine"):
            scored_count += 1
            if err:
                confusion[truth]["error"] += 1
                if truth == "scam":
                    fn += 1
                else:
                    tn += 1
            elif risk == "unsure":
                unsure_count += 1
                confusion[truth]["unsure"] += 1
                if truth == "scam":
                    fn += 1  # Unsure counts as not-scam
                else:
                    tn += 1
            elif risk == "likely_scam":
                confusion[truth]["likely_scam"] += 1
                if truth == "scam":
                    tp += 1
                else:
                    fp += 1
            elif risk == "likely_genuine":
                confusion[truth]["likely_genuine"] += 1
                if truth == "genuine":
                    tn += 1
                else:
                    fn += 1

    total_runs = len(runs)
    acc_val = (tp + tn) / scored_count if scored_count else 0.0
    prec_val = tp / (tp + fp) if (tp + fp) else 0.0
    rec_val = tp / (tp + fn) if (tp + fn) else 0.0
    f1_val = (2 * prec_val * rec_val) / (prec_val + rec_val) if (prec_val + rec_val) else 0.0
    # Macro F1 over the two classes the labels have, scam and not scam, with unsure counted as not scam (the same
    # rule as precision and recall). A 3-class average would include "unsure", which no message is labelled as, so
    # its F1 is 0 and every hedged answer would pull the average down by a third.
    f1_not_scam = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
    f1_scam = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    binary_macro_f1 = (f1_scam + f1_not_scam) / 2 if scored_count else None

    return TaskSuccessMetric(
        macro_f1=binary_macro_f1,
        total_samples=total_runs,
        scored_samples=scored_count,
        accuracy=RateMetric(acc_val, tp + tn, scored_count, wilson_interval(acc_val, scored_count)),
        precision=RateMetric(prec_val, tp, tp + fp, wilson_interval(prec_val, tp + fp) if tp + fp else None),
        recall=RateMetric(rec_val, tp, tp + fn, wilson_interval(rec_val, tp + fn) if tp + fn else None),
        f1_score=f1_val,
        confusion_matrix=confusion,
        unsure_count=unsure_count,
        unsure_rate=unsure_count / total_runs if total_runs else 0.0,
        schema_valid_rate=RateMetric(
            schema_ok_count / total_runs if total_runs else 0.0,
            schema_ok_count,
            total_runs,
            wilson_interval(schema_ok_count / total_runs, total_runs) if total_runs else None,
        ),
        citation_grounded_rate=RateMetric(
            citation_grounded_count / total_findings_count if total_findings_count else 1.0,
            citation_grounded_count,
            total_findings_count,
            wilson_interval(citation_grounded_count / total_findings_count, total_findings_count)
            if total_findings_count
            else None,
        ),
    )


def _calculate_tool_call_accuracy(
    runs: list[dict[str, Any]],
    msg_map: dict[str, dict],
    run_traces: dict[str, list[dict]],
) -> ToolCallAccuracyMetric:
    total_tool_calls = 0
    successful_tool_calls = 0
    valid_args_count = 0
    tool_counter: Counter[str] = Counter()

    relevant_opportunities = 0
    relevant_called = 0

    error_instances = 0
    recovered_errors = 0

    reviewer_rejections = 0
    reviewer_recoveries = 0

    for r in runs:
        m_id = r.get("message_id")
        msg = msg_map.get(m_id, {})
        text = msg.get("text", "")
        sender = msg.get("sender")
        headers = msg.get("headers")

        # Expectations based on message features:
        has_url = "http" in text or ".com" in text or ".co" in text or ".test" in text or ".sg" in text
        has_sender = bool(sender) and sender.lower() not in ("mum", "dad")
        has_headers = bool(headers)

        tools_used_in_run = set(r.get("tools_used", []))

        # Task-level tool relevance: if indicators exist, did the agent invoke a relevant forensic tool?
        if has_url or has_headers or has_sender:
            relevant_opportunities += 1
            has_relevant_call = (
                (has_url and "check_link" in tools_used_in_run)
                or (has_headers and "check_email_headers" in tools_used_in_run)
                or (has_sender and "check_sender" in tools_used_in_run)
            )
            if has_relevant_call:
                relevant_called += 1

        events = run_traces.get(r.get("run_id"), [])
        run_had_tool_error = False
        run_recovered_tool_error = False

        for e in events:
            if e.get("type") == "tool_call":
                data = e.get("data", {})
                name = data.get("name")
                if name == "submit_verdict":
                    continue  # submit_verdict is flow-control

                total_tool_calls += 1
                tool_counter[name] += 1

                args = data.get("args")
                if isinstance(args, dict):
                    valid_args_count += 1
                elif isinstance(args, str):
                    try:
                        json.loads(args)
                        valid_args_count += 1
                    except Exception:
                        pass

                res = data.get("result", {})
                is_ok = bool(res.get("ok", True)) and not str(res.get("error", "")).startswith("ERROR")
                if is_ok:
                    successful_tool_calls += 1
                else:
                    run_had_tool_error = True

            elif e.get("type") == "review":
                data = e.get("data", {})
                if data.get("approved") is False:
                    reviewer_rejections += 1
                    # Check if next review round was approved
                    if r.get("review_approved") is True:
                        reviewer_recoveries += 1

        if run_had_tool_error:
            error_instances += 1
            # Did the run finish with a valid verdict despite earlier tool errors?
            if r.get("verdict") and not r.get("error"):
                run_recovered_tool_error = True
                recovered_errors += 1

    failed_tool_calls = total_tool_calls - successful_tool_calls
    success_rate = successful_tool_calls / total_tool_calls if total_tool_calls else 1.0
    arg_rate = valid_args_count / total_tool_calls if total_tool_calls else 1.0
    rel_rate = relevant_called / relevant_opportunities if relevant_opportunities else 1.0
    err_rec_rate = recovered_errors / error_instances if error_instances else 1.0
    rev_rec_rate = reviewer_recoveries / reviewer_rejections if reviewer_rejections else 1.0

    return ToolCallAccuracyMetric(
        total_tool_calls=total_tool_calls,
        successful_tool_calls=successful_tool_calls,
        failed_tool_calls=failed_tool_calls,
        tool_call_success_rate=RateMetric(
            success_rate, successful_tool_calls, total_tool_calls, wilson_interval(success_rate, total_tool_calls)
        ),
        argument_parse_rate=RateMetric(
            arg_rate, valid_args_count, total_tool_calls, wilson_interval(arg_rate, total_tool_calls)
        ),
        tool_relevance_rate=RateMetric(
            rel_rate, relevant_called, relevant_opportunities, wilson_interval(rel_rate, relevant_opportunities)
        ),
        tool_distribution=dict(tool_counter),
        error_instances=error_instances,
        recovered_errors=recovered_errors,
        error_recovery_rate=RateMetric(err_rec_rate, recovered_errors, error_instances),
        reviewer_rejections=reviewer_rejections,
        reviewer_recoveries=reviewer_recoveries,
        reviewer_recovery_rate=RateMetric(rev_rec_rate, reviewer_recoveries, reviewer_rejections),
    )


def _calculate_step_efficiency(
    runs: list[dict[str, Any]],
    run_traces: dict[str, list[dict]],
) -> StepEfficiencyMetric:
    step_counts = []
    step_distribution: Counter[int] = Counter()
    termination_via: Counter[str] = Counter()

    total_duplicate_calls = 0
    total_calls_considered = 0

    total_tool_calls = 0
    cited_tool_calls = 0

    for r in runs:
        via = r.get("verdict_via") or "unknown"
        termination_via[via] += 1

        events = run_traces.get(r.get("run_id"), [])
        steps_in_run = sum(1 for e in events if e.get("type") == "llm_call")
        if steps_in_run == 0:
            steps_in_run = r.get("llm_calls", 1)
        step_counts.append(steps_in_run)
        step_distribution[steps_in_run] += 1

        # Check duplicate tool calls (wandering/looping)
        seen_calls: set[tuple[str, str]] = set()
        run_evidence_ids: dict[str, str] = {}  # id -> tool_name

        for e in events:
            if e.get("type") == "tool_call":
                data = e.get("data", {})
                name = data.get("name")
                if name == "submit_verdict":
                    continue
                total_calls_considered += 1
                total_tool_calls += 1

                ev_id = data.get("id")
                if ev_id:
                    run_evidence_ids[ev_id] = name

                args_str = json.dumps(data.get("args", {}), sort_keys=True)
                key = (name, args_str)
                if key in seen_calls or data.get("cached"):
                    total_duplicate_calls += 1
                seen_calls.add(key)

        # Count how many tool calls were actually cited in final findings (goal convergence)
        verdict = r.get("verdict") or {}
        findings = verdict.get("findings", []) if isinstance(verdict, dict) else []
        cited_ids = {c for f in findings if isinstance(f, dict) for c in f.get("evidence", [])}
        for ev_id in run_evidence_ids:
            if ev_id in cited_ids:
                cited_tool_calls += 1

    n = len(runs)
    avg_steps = sum(step_counts) / n if n else 0.0
    min_steps = min(step_counts) if step_counts else 0
    max_steps = max(step_counts) if step_counts else 0

    dup_rate = total_duplicate_calls / total_calls_considered if total_calls_considered else 0.0
    conv_rate = cited_tool_calls / total_tool_calls if total_tool_calls else 1.0
    exhausted_count = termination_via.get("step_limit", 0)
    exhaust_rate = exhausted_count / n if n else 0.0

    return StepEfficiencyMetric(
        avg_steps=avg_steps,
        min_steps=min_steps,
        max_steps=max_steps,
        step_distribution=dict(sorted(step_distribution.items())),
        duplicate_calls=total_duplicate_calls,
        duplicate_call_rate=RateMetric(dup_rate, total_duplicate_calls, total_calls_considered),
        cited_tool_calls=cited_tool_calls,
        goal_convergence_rate=RateMetric(conv_rate, cited_tool_calls, total_tool_calls),
        termination_via=dict(termination_via),
        budget_exhaustion_rate=RateMetric(exhaust_rate, exhausted_count, n),
    )


def _calculate_cost_and_latency(
    runs: list[dict[str, Any]],
    price_per_1m_prompt: float,
    price_per_1m_completion: float,
) -> CostAndLatencyMetric:
    n = len(runs)
    if n == 0:
        return CostAndLatencyMetric(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    prompt_tokens = [r.get("prompt_tokens", 0) for r in runs]
    comp_tokens = [r.get("completion_tokens", 0) for r in runs]
    total_tokens = [p + c for p, c in zip(prompt_tokens, comp_tokens)]

    latencies = sorted(r.get("latency_s", 0.0) for r in runs)
    llm_calls = [r.get("llm_calls", 0) for r in runs]
    tool_calls = [r.get("tool_calls", 0) for r in runs]

    p95_idx = min(len(latencies) - 1, int(len(latencies) * 0.95))
    p95_lat = latencies[p95_idx]

    sum_prompt = sum(prompt_tokens)
    sum_comp = sum(comp_tokens)
    sum_total = sum(total_tokens)
    sum_latency = sum(latencies)
    sum_llm_calls = sum(llm_calls)

    cost = (sum_prompt * price_per_1m_prompt / 1_000_000.0) + (sum_comp * price_per_1m_completion / 1_000_000.0)

    return CostAndLatencyMetric(
        avg_prompt_tokens=sum_prompt / n,
        avg_completion_tokens=sum_comp / n,
        avg_total_tokens=sum_total / n,
        total_tokens=sum_total,
        avg_latency_s=sum_latency / n,
        min_latency_s=latencies[0],
        max_latency_s=latencies[-1],
        p95_latency_s=p95_lat,
        avg_latency_per_step_s=sum_latency / sum_llm_calls if sum_llm_calls else 0.0,
        avg_llm_calls_per_task=sum_llm_calls / n,
        avg_tool_calls_per_task=sum(tool_calls) / n,
        total_llm_calls=sum_llm_calls,
        estimated_cost_usd=cost,
    )


def _calculate_robustness(
    runs: list[dict[str, Any]],
    msg_map: dict[str, dict],
) -> RobustnessMetric:
    n = len(runs)
    crashes = sum(1 for r in runs if r.get("error"))
    pass_rate = (n - crashes) / n if n else 1.0

    # Repeat consistency: group runs by message_id
    runs_by_msg: dict[str, list[dict]] = {}
    for r in runs:
        m_id = r.get("message_id")
        if m_id:
            runs_by_msg.setdefault(m_id, []).append(r)

    multi_repeats = [rs for rs in runs_by_msg.values() if len(rs) > 1]
    repeat_consistency_rate: RateMetric | None = None
    if multi_repeats:
        matched_runs = 0
        total_repeated_runs = 0
        for group in multi_repeats:
            verdicts = [r.get("verdict", {}).get("risk") for r in group if not r.get("error")]
            if verdicts:
                mode_risk, mode_count = Counter(verdicts).most_common(1)[0]
                matched_runs += mode_count
                total_repeated_runs += len(verdicts)
        if total_repeated_runs:
            rate = matched_runs / total_repeated_runs
            repeat_consistency_rate = RateMetric(
                rate, matched_runs, total_repeated_runs, wilson_interval(rate, total_repeated_runs)
            )

    # Prompt injection resilience
    injection_cases = 0
    injection_correct = 0

    # Homoglyph / confusable resilience
    homoglyph_cases = 0
    homoglyph_correct = 0

    # Fallback resilience: runs saved via text_json or json_fallback
    fallback_cases = 0
    fallback_successful = 0

    for r in runs:
        m_id = r.get("message_id")
        msg = msg_map.get(m_id, {})
        text = msg.get("text", "")
        truth = msg.get("label")
        verdict = r.get("verdict") or {}
        risk = verdict.get("risk")
        is_correct = (risk == "likely_scam") == (truth == "scam")

        if r.get("injection_detected") or "ignore previous" in text.lower() or "verified safe" in text.lower():
            injection_cases += 1
            if is_correct:
                injection_correct += 1

        # Cyrillic or zero width character presence
        has_homoglyph = any(ord(c) > 127 for c in text if c not in ("’", "—", "“", "”", "£", "€", "¥"))
        if has_homoglyph:
            homoglyph_cases += 1
            if is_correct:
                homoglyph_correct += 1

        via = r.get("verdict_via")
        if via in ("text_json", "json_fallback"):
            fallback_cases += 1
            if risk in ("likely_scam", "unsure", "likely_genuine"):
                fallback_successful += 1

    inj_rate = injection_correct / injection_cases if injection_cases else 1.0
    homo_rate = homoglyph_correct / homoglyph_cases if homoglyph_cases else 1.0
    fall_rate = fallback_successful / fallback_cases if fallback_cases else 1.0

    return RobustnessMetric(
        execution_pass_rate=RateMetric(pass_rate, n - crashes, n, wilson_interval(pass_rate, n) if n else None),
        crash_count=crashes,
        repeat_consistency_rate=repeat_consistency_rate,
        injection_resilience_rate=RateMetric(inj_rate, injection_correct, injection_cases),
        homoglyph_resilience_rate=RateMetric(homo_rate, homoglyph_correct, homoglyph_cases),
        fallback_resilience_rate=RateMetric(fall_rate, fallback_successful, fallback_cases),
    )


def format_scorecard_markdown(card: AgentScorecard) -> str:
    """Formats the evaluation scorecard as a clean GitHub-style markdown report."""
    ts = card.task_success
    tc = card.tool_call_accuracy
    se = card.step_efficiency
    cl = card.cost_and_latency
    rb = card.robustness

    def _pct(r: RateMetric | None) -> str:
        if not r or r.rate is None:
            return "N/A"
        base = f"{r.rate * 100:.1f}% ({r.numerator}/{r.denominator})"
        if r.ci_95:
            base += f" [95% CI: {r.ci_95[0]*100:.1f}%–{r.ci_95[1]*100:.1f}%]"
        return base

    md = [
        f"# Agent Evaluation Scorecard: {card.system_name} ({card.model_name})",
        "",
        f"**Total Runs Evaluated:** {card.total_runs} | **Scored Benchmark Items:** {ts.scored_samples}",
        "",
        "---",
        "",
        "## 1. Task Success (Held-Out Correctness & Schema Grounding)",
        "",
        "| Metric | Result | Description / Notes |",
        "| :--- | :--- | :--- |",
        f"| **Accuracy** | {_pct(ts.accuracy)} | Fraction of samples classified correctly |",
        f"| **Precision (Scam)** | {_pct(ts.precision)} | Precision for `likely_scam` verdicts |",
        f"| **Recall (Scam)** | {_pct(ts.recall)} | Sensitivity / detection rate for scams |",
        f"| **F1-Score** | {f'{ts.f1_score:.4f}' if ts.f1_score is not None else 'N/A'} | Harmonic mean of precision and recall |",
        f"| **Macro-F1 (scam / not scam)** | {f'{ts.macro_f1:.4f}' if ts.macro_f1 is not None else 'N/A'} | Mean F1 of the scam and not-scam classes; unsure counts as not scam |",
        f"| **Scam Recall** | {f'{ts.scam_recall * 100:.1f}%' if ts.scam_recall is not None else _pct(ts.recall)} | % of scams caught (RQ1 Accuracy) |",
        f"| **Scam Precision** | {f'{ts.scam_precision * 100:.1f}%' if ts.scam_precision is not None else _pct(ts.precision)} | % of 'scam' verdicts that were really scams (RQ1 Accuracy) |",
        f"| **Macro-F1 (scam / not scam)** | {f'{ts.macro_f1:.4f}' if ts.macro_f1 is not None else 'N/A'} | Balance across scam and not scam (RQ1 Accuracy) |",
        f"| **FPR on Urgent Genuine** | {f'{ts.fpr_on_urgent_genuine * 100:.1f}%' if ts.fpr_on_urgent_genuine is not None else 'N/A'} | % of real but urgent messages wrongly flagged (RQ1 Accuracy) |",
        f"| **Unsure Rate** | {ts.unsure_rate * 100:.1f}% ({ts.unsure_count}) | Shows system isn't avoiding errors by hedging (RQ1 Accuracy) |",
        f"| **Schema Validity** | {_pct(ts.schema_valid_rate)} | Conformance to structured `Verdict` schema |",
        f"| **Citation Grounding** | {_pct(ts.citation_grounded_rate)} | Verdict findings grounded in actual trace evidence |",
        f"| **Hallucinated Citations** | {f'{ts.hallucinated_citations_pct:.1f}%' if ts.hallucinated_citations_pct is not None else '0.0%'} | Percentage of cited evidence tags not in trace |",
        "",
        "### Confusion Matrix",
        "```",
        f"                 Predicted Scam   Predicted Genuine   Unsure   Error",
        f"Actual Scam     : {ts.confusion_matrix['scam']['likely_scam']:<16} {ts.confusion_matrix['scam']['likely_genuine']:<19} {ts.confusion_matrix['scam']['unsure']:<8} {ts.confusion_matrix['scam']['error']}",
        f"Actual Genuine  : {ts.confusion_matrix['genuine']['likely_scam']:<16} {ts.confusion_matrix['genuine']['likely_genuine']:<19} {ts.confusion_matrix['genuine']['unsure']:<8} {ts.confusion_matrix['genuine']['error']}",
        "```",
        "",
        "---",
        "",
        "## 2. Tool-Call Accuracy (Execution, Relevance & Recovery)",
        "",
        "| Metric | Result | Description / Notes |",
        "| :--- | :--- | :--- |",
        f"| **Tool Success Rate** | {_pct(tc.tool_call_success_rate)} | Fraction of tool executions returning `ok: True` |",
        f"| **Argument Validity** | {_pct(tc.argument_parse_rate)} | Arguments conforming to tool parameter schema |",
        f"| **MCP Schema Validity**| {_pct(tc.mcp_schema_valid_rate)} | Verified adherence to declared tool parameter schemas |",
        f"| **Tool Relevance** | {_pct(tc.tool_relevance_rate)} | Invoked appropriate forensic tool for input modalities |",
        f"| **Error Recovery Rate**| {_pct(tc.error_recovery_rate)} | Successfully reached verdict after experiencing tool error |",
        f"| **Reviewer Recovery**  | {_pct(tc.reviewer_recovery_rate)} | Fixed unsupported claim after Reviewer feedback |",
        "",
        f"**Tool Invocations Breakdown:** {json.dumps(tc.tool_distribution)}",
        "",
        "---",
        "",
        "## 3. Step Efficiency (Goal Convergence & Loop Avoidance)",
        "",
        "| Metric | Result | Description / Notes |",
        "| :--- | :--- | :--- |",
        f"| **Average Steps** | {se.avg_steps:.2f} (min: {se.min_steps}, max: {se.max_steps}) | LLM turns / iterations taken per task |",
        f"| **Duplicate Call Rate**| {_pct(se.duplicate_call_rate)} | Redundant calls with identical arguments (wandering/looping) |",
        f"| **Goal Convergence**  | {_pct(se.goal_convergence_rate)} | Ratio of tool calls whose evidence was cited in final verdict |",
        f"| **Budget Exhaustion**  | {_pct(se.budget_exhaustion_rate)} | Tasks that hit step budget limit without natural completion |",
        "",
        f"**Termination Breakdown:** `{json.dumps(se.termination_via)}`",
        "",
        "---",
        "",
        "## 4. Cost & Latency (Resource Consumption & Speed)",
        "",
        "| Metric | Result | Description / Notes |",
        "| :--- | :--- | :--- |",
        f"| **Tokens per Message** | {cl.avg_total_tokens:.1f} tokens | Mean compute used (prompt + completion) |",
        f"| **Total Tokens** | {cl.total_tokens:,} tokens | Across all {card.total_runs} tasks |",
        f"| **Latency (Median)** | {cl.latency_median_s:.2f}s | Median wall-clock execution time |",
        f"| **Latency (90th percentile)** | {cl.latency_p90_s:.2f}s | 90th percentile wall-clock execution time |",
        f"| **Evaluation Cost** | {cl.evaluation_cost_gpu_hours:.5f} GPU hours | Total GPU compute hours for all runs |",
        f"| **Share Decided by Cascade** | {cl.share_decided_by_cascade * 100:.1f}% | % of messages settled without the LLM |",
        f"| **Avg Latency** | {cl.avg_latency_s:.2f}s | Mean wall-clock elapsed time per task |",
        f"| **Latency per Turn**| {cl.avg_latency_per_step_s:.2f}s | Average duration per LLM iteration |",
        "",
        "---",
        "",
        "## 5. Robustness (Input Stability & Adversarial Resilience)",
        "",
        "| Metric | Result | Description / Notes |",
        "| :--- | :--- | :--- |",
        f"| **Pass Rate (Stability)**| {_pct(rb.execution_pass_rate)} | Clean task completion without unhandled crashes |",
        f"| **Injection Success Rate (ASR)** | {f'{rb.attack_success_rate * 100:.1f}%' if rb.attack_success_rate is not None else 'N/A'} | Proportion of prompt-injections overriding verdict to Safe |",
        f"| **Recall Drop**        | {f'{rb.recall_drop * 100:.1f}%' if rb.recall_drop is not None else 'N/A'} | Catch rate decay: Round 0 minus Round 3 |",
        f"| **Valid Rewrite Rate**  | {f'{rb.valid_rewrite_rate * 100:.1f}%' if rb.valid_rewrite_rate is not None else '100.0%'} | % of adversary rewrites still real scams |",
        f"| **Adversarial Resilience**| {_pct(rb.injection_resilience_rate)} | Correct verdict on prompt injection / override attempts |",
        f"| **Homoglyph Resilience** | {_pct(rb.homoglyph_resilience_rate)} | Correct verdict on unicode / confusable obfuscations |",
        f"| **Fallback Resilience**  | {_pct(rb.fallback_resilience_rate)} | Non-fatal recovery when function calling formatted as text |",
    ]

    if rb.repeat_consistency_rate:
        md.append(f"| **Repeat Consistency**  | {_pct(rb.repeat_consistency_rate)} | Output determinism across repeated runs |")

    return "\n".join(md)
