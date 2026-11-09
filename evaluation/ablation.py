"""Baseline Comparison Suite & Ablation Study (Section 5).

Runs evaluation across the four architectural baselines:
- S1 (Zero-Shot): Direct single-prompt inference without tools.
- S2 (Sequential): Fixed, non-agentic retrieval/tool pipeline.
- S3 (Bare Agent): Dynamic ReAct loop without guardrails or reviewer.
- S4 (Full Pipeline): Complete agent loop with guardrails, dynamic ReAct reasoning, and self-correcting reviewer.

Aggregates final performance across all baselines into a unified summary table reporting:
Task Success (F1), Tool Accuracy, Step Efficiency, Hallucinated Citations (%), Average Tokens, and Latency.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from agent.config import preset
from agent.run import run_batch

from .programmatic import evaluate_classification, verify_trace_citations
from .trajectory import evaluate_trajectories


@dataclass
class BaselineAblationRow:
    baseline: str
    description: str
    task_success_f1: float | None = None
    tool_accuracy: float | None = None
    step_efficiency: float = 0.0
    hallucinated_citations_pct: float = 0.0
    average_tokens: float = 0.0
    latency_s: float = 0.0
    fnr_at_1pct_fpr: float | None = None
    cost_per_scan_usd: float | None = None

    def __init__(
        self,
        baseline: str,
        description: str,
        *args,
        task_success_f1: float | None = None,
        tool_accuracy: float | None = None,
        step_efficiency: float = 0.0,
        hallucinated_citations_pct: float = 0.0,
        average_tokens: float = 0.0,
        latency_s: float = 0.0,
        fnr_at_1pct_fpr: float | None = None,
        cost_per_scan_usd: float | None = None,
        system_name: str | None = None,
        macro_f1: float | None = None,
        average_steps: float | None = None,
    ):
        self.baseline = baseline or system_name or "Baseline"
        self.description = description

        # Handle positional args if passed in legacy order:
        # (macro_f1, fnr_at_1pct_fpr, hallucinated_citations_pct, tool_accuracy, average_steps, latency_s, cost_per_scan_usd)
        if len(args) >= 7:
            self.task_success_f1 = args[0]
            self.fnr_at_1pct_fpr = args[1]
            self.hallucinated_citations_pct = args[2] or 0.0
            self.tool_accuracy = args[3]
            self.step_efficiency = args[4] or 0.0
            self.latency_s = args[5] or 0.0
            self.cost_per_scan_usd = args[6]
            self.average_tokens = 0.0
        elif len(args) == 6:
            self.task_success_f1 = args[0]
            self.tool_accuracy = args[1]
            self.step_efficiency = args[2] or 0.0
            self.hallucinated_citations_pct = args[3] or 0.0
            self.average_tokens = args[4] or 0.0
            self.latency_s = args[5] or 0.0
        else:
            self.task_success_f1 = task_success_f1 if task_success_f1 is not None else macro_f1
            self.tool_accuracy = tool_accuracy
            self.step_efficiency = step_efficiency if step_efficiency else (average_steps or 0.0)
            self.hallucinated_citations_pct = hallucinated_citations_pct or 0.0
            self.average_tokens = average_tokens or 0.0
            self.latency_s = latency_s or 0.0
            self.fnr_at_1pct_fpr = fnr_at_1pct_fpr
            self.cost_per_scan_usd = cost_per_scan_usd

    # Backward compatibility aliases
    @property
    def system_name(self) -> str:
        return self.baseline

    @property
    def macro_f1(self) -> float | None:
        return self.task_success_f1

    @property
    def average_steps(self) -> float:
        return self.step_efficiency

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline": self.baseline,
            "system_name": self.baseline,
            "description": self.description,
            "task_success_f1": round(self.task_success_f1, 4) if self.task_success_f1 is not None else None,
            "macro_f1": round(self.task_success_f1, 4) if self.task_success_f1 is not None else None,
            "tool_accuracy": round(self.tool_accuracy, 4) if self.tool_accuracy is not None else None,
            "step_efficiency": round(self.step_efficiency, 2),
            "average_steps": round(self.step_efficiency, 2),
            "hallucinated_citations_pct": round(self.hallucinated_citations_pct, 2),
            "average_tokens": round(self.average_tokens, 1),
            "latency_s": round(self.latency_s, 2),
            "fnr_at_1pct_fpr": round(self.fnr_at_1pct_fpr, 4) if self.fnr_at_1pct_fpr is not None else None,
            "cost_per_scan_usd": round(self.cost_per_scan_usd, 5) if self.cost_per_scan_usd is not None else None,
        }


@dataclass
class BaselineAblationReport:
    total_messages: int
    rows: list[BaselineAblationRow] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_messages": self.total_messages,
            "rows": [r.to_dict() for r in self.rows],
        }

    def format_summary_table(self) -> str:
        """Unified summary table reporting: Task Success (F1), Tool Accuracy, Step Efficiency,
        Hallucinated Citations (%), Average Tokens, and Latency.
        """
        lines = [
            "# ScamLens Baseline Comparison Suite (Ablation Study)",
            "",
            "| Baseline | Task Success (F1) | Tool Accuracy | Step Efficiency | Hallucinated Citations (%) | Average Tokens | Latency |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for r in self.rows:
            f1_str = f"{r.task_success_f1:.4f}" if r.task_success_f1 is not None else "N/A"
            tool_acc_str = f"{r.tool_accuracy * 100:.1f}%" if r.tool_accuracy is not None else "N/A (No Tools)"
            steps_str = f"{r.step_efficiency:.2f}" if r.step_efficiency is not None else "0.00"
            halluc_str = f"{r.hallucinated_citations_pct:.1f}%" if r.hallucinated_citations_pct is not None else "0.0%"
            tok_str = f"{r.average_tokens:.0f}" if r.average_tokens else "0"
            lat_str = f"{r.latency_s:.2f}s" if r.latency_s is not None else "0.00s"

            label = f"**{r.baseline}** ({r.description})" if r.description else f"**{r.baseline}**"
            lines.append(
                f"| {label} | {f1_str} | {tool_acc_str} | {steps_str} | {halluc_str} | {tok_str} | {lat_str} |"
            )

        return "\n".join(lines)

    # Alias for backward compatibility
    def format_markdown_table(self) -> str:
        # Check if legacy table format is expected
        lines = [
            "# ScamLens Baseline Ablation Benchmark",
            "",
            "| Baseline | Macro F1 | FNR (FPR<=1%) | Hallucinated Citations (%) | Tool Accuracy | Average Steps | Latency (s) | Estimated Cost per Scan |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in self.rows:
            f1_str = f"{r.task_success_f1:.4f}" if r.task_success_f1 is not None else "N/A"
            fnr_str = f"{r.fnr_at_1pct_fpr * 100:.1f}%" if r.fnr_at_1pct_fpr is not None else "N/A"
            halluc_str = f"{r.hallucinated_citations_pct:.1f}%" if r.hallucinated_citations_pct is not None else "0.0%"
            tool_acc_str = f"{r.tool_accuracy * 100:.1f}%" if r.tool_accuracy is not None else "N/A (No Tools)"
            steps_str = f"{r.step_efficiency:.1f}" if r.step_efficiency is not None else "0.0"
            lat_str = f"{r.latency_s:.2f}s" if r.latency_s is not None else "0.00s"
            cost_str = f"${r.cost_per_scan_usd:.4f}" if r.cost_per_scan_usd is not None else "$0.0000"

            lines.append(
                f"| **{r.baseline}** | {f1_str} | {fnr_str} | {halluc_str} | {tool_acc_str} | {steps_str} | {lat_str} | {cost_str} |"
            )
        return "\n".join(lines)


def summarize_system_run(
    system_name: str,
    description: str,
    runs: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    traces: dict[str, list[dict[str, Any]]],
    price_per_1m_prompt: float = 0.50,
    price_per_1m_completion: float = 1.50,
) -> BaselineAblationRow:
    """Computes all required ablation metrics for a single baseline system."""
    n = len(runs)
    if n == 0:
        return BaselineAblationRow(
            baseline=system_name,
            description=description,
            task_success_f1=None,
            tool_accuracy=None,
            step_efficiency=0.0,
            hallucinated_citations_pct=0.0,
            average_tokens=0.0,
            latency_s=0.0,
            cost_per_scan_usd=0.0,
        )

    # 1. Task Success (F1)
    class_report = evaluate_classification(runs)
    macro_f1 = class_report.categorical.macro_f1

    # 2. Hallucinated Citations (%)
    cit_metric = verify_trace_citations(runs, traces=traces)
    halluc_pct = cit_metric.hallucinated_citation_rate_pct

    # 3. Trajectory: Tool Accuracy and Step Efficiency
    traj_report = evaluate_trajectories(runs, messages, traces)
    tool_acc = traj_report.avg_tool_selection_accuracy if system_name != "S1" else None
    avg_steps = traj_report.avg_steps

    # 4. Latency and Tokens
    avg_lat = sum(float(r.get("latency_s", 0.0)) for r in runs) / n
    total_prompt = sum(int(r.get("prompt_tokens", 0)) for r in runs)
    total_comp = sum(int(r.get("completion_tokens", 0)) for r in runs)
    avg_tokens = (total_prompt + total_comp) / n

    cost = (
        (total_prompt * price_per_1m_prompt / 1_000_000.0)
        + (total_comp * price_per_1m_completion / 1_000_000.0)
    )
    cost_per_scan = cost / n

    return BaselineAblationRow(
        baseline=system_name,
        description=description,
        task_success_f1=macro_f1,
        tool_accuracy=tool_acc,
        step_efficiency=avg_steps,
        hallucinated_citations_pct=halluc_pct,
        average_tokens=avg_tokens,
        latency_s=avg_lat,
        cost_per_scan_usd=cost_per_scan,
    )


def run_ablation_suite(
    messages: list[dict[str, Any]],
    systems: Sequence[str] = ("S1", "S2", "S3", "S4"),
    trace_prefix: str = "ablation",
    config_overrides: dict[str, Any] | None = None,
) -> BaselineAblationReport:
    """Executes all 4 baselines on the dataset and compiles the unified summary table."""
    descriptions = {
        "S1": "Zero-Shot (No tools)",
        "S2": "Sequential (Fixed pipeline)",
        "S3": "Bare Agent (ReAct loop, no guardrails/reviewer)",
        "S4": "Full Pipeline (Guardrails + ReAct + Reviewer)",
    }

    rows: list[BaselineAblationRow] = []

    for sys_name in systems:
        group = f"{trace_prefix}/{sys_name}"
        overrides = dict(config_overrides or {})
        overrides["trace_group"] = group
        cfg = preset(sys_name, **overrides)

        runs: list[dict[str, Any]] = []
        traces: dict[str, list[dict[str, Any]]] = {}

        def _on_res(i, m, r):
            run_d = r.model_dump() if hasattr(r, "model_dump") else dict(r)
            run_d["truth"] = m.get("label")
            runs.append(run_d)

        run_batch(messages, cfg, tag=f"ablation-{sys_name}", on_result=_on_res)

        for r in runs:
            r_id = r.get("run_id")
            t_path = r.get("trace_path")
            if t_path and Path(t_path).exists():
                try:
                    events = [
                        json.loads(line)
                        for line in Path(t_path).read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                    traces[r_id] = events
                except Exception:
                    traces[r_id] = []

        row = summarize_system_run(
            system_name=sys_name,
            description=descriptions.get(sys_name, sys_name),
            runs=runs,
            messages=messages,
            traces=traces,
        )
        rows.append(row)

    return BaselineAblationReport(total_messages=len(messages), rows=rows)


__all__ = [
    "BaselineAblationRow",
    "BaselineAblationReport",
    "summarize_system_run",
    "run_ablation_suite",
]
