"""Baseline Ablation Runner & Comparison Table (Module 6).

Runs evaluation across all 4 system baselines:
- S1: Zero-Shot (No tools, direct inference)
- S2: Sequential (Fixed pipeline, runs all tools sequentially + 1 synthesis LLM call)
- S3: Bare Agent (ReAct loop, no guardrails, no reviewer)
- S4: Full Pipeline (Harness guardrails + ReAct loop + Self-Correcting Reviewer)

Aggregates output into the standardized comparative Markdown table:
| System | Macro F1 | FNR (FPR<=1%) | Hallucinated Citations (%) | Tool Accuracy | Average Steps | Latency (s) | Estimated Cost per Scan |
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from agent.config import AgentConfig, preset
from agent.run import run_batch

from .classification import evaluate_classification
from .grounding import evaluate_grounding
from .trajectory import evaluate_trajectories


@dataclass
class BaselineAblationRow:
    system_name: str
    description: str
    macro_f1: float | None
    fnr_at_1pct_fpr: float | None
    hallucinated_citations_pct: float
    tool_accuracy: float | None
    average_steps: float
    latency_s: float
    cost_per_scan_usd: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "description": self.description,
            "macro_f1": round(self.macro_f1, 4) if self.macro_f1 is not None else None,
            "fnr_at_1pct_fpr": (
                round(self.fnr_at_1pct_fpr, 4) if self.fnr_at_1pct_fpr is not None else None
            ),
            "hallucinated_citations_pct": round(self.hallucinated_citations_pct, 2),
            "tool_accuracy": round(self.tool_accuracy, 4) if self.tool_accuracy is not None else None,
            "average_steps": round(self.average_steps, 2),
            "latency_s": round(self.latency_s, 2),
            "cost_per_scan_usd": round(self.cost_per_scan_usd, 5),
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

    def format_markdown_table(self) -> str:
        """Renders the exact benchmark markdown table requested in the specification."""
        lines = [
            "# ScamLens Baseline Ablation Benchmark",
            "",
            "| Baseline | Macro F1 | FNR (FPR<=1%) | Hallucinated Citations (%) | Tool Accuracy | Average Steps | Latency (s) | Estimated Cost per Scan |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]

        for r in self.rows:
            f1_str = f"{r.macro_f1:.4f}" if r.macro_f1 is not None else "N/A"
            fnr_str = f"{r.fnr_at_1pct_fpr * 100:.1f}%" if r.fnr_at_1pct_fpr is not None else "N/A"
            halluc_str = f"{r.hallucinated_citations_pct:.1f}%"
            tool_acc_str = f"{r.tool_accuracy * 100:.1f}%" if r.tool_accuracy is not None else "N/A (No Tools)"
            steps_str = f"{r.average_steps:.1f}"
            lat_str = f"{r.latency_s:.2f}s"
            cost_str = f"${r.cost_per_scan_usd:.4f}"

            lines.append(
                f"| **{r.system_name}** | {f1_str} | {fnr_str} | {halluc_str} | {tool_acc_str} | {steps_str} | {lat_str} | {cost_str} |"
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
            system_name=system_name,
            description=description,
            macro_f1=None,
            fnr_at_1pct_fpr=None,
            hallucinated_citations_pct=0.0,
            tool_accuracy=None,
            average_steps=0.0,
            latency_s=0.0,
            cost_per_scan_usd=0.0,
        )

    # 1. Classification
    class_report = evaluate_classification(runs, target_fpr=0.01)
    macro_f1 = class_report.categorical.macro_f1
    fnr_1pct = class_report.asymmetric_risk.fnr_at_target_fpr

    # 2. Grounding
    ground_report = evaluate_grounding(runs, messages, traces)
    halluc_pct = ground_report.citation_grounding.hallucinated_citation_rate_pct

    # 3. Trajectory
    traj_report = evaluate_trajectories(runs, messages, traces)
    tool_acc = traj_report.avg_tool_selection_accuracy if system_name != "S1" else None
    avg_steps = traj_report.avg_steps

    # 4. Latency and Cost
    avg_lat = sum(r.get("latency_s", 0.0) for r in runs) / n
    total_prompt = sum(r.get("prompt_tokens", 0) for r in runs)
    total_comp = sum(r.get("completion_tokens", 0) for r in runs)
    cost = (
        (total_prompt * price_per_1m_prompt / 1_000_000.0)
        + (total_comp * price_per_1m_completion / 1_000_000.0)
    )
    cost_per_scan = cost / n

    return BaselineAblationRow(
        system_name=system_name,
        description=description,
        macro_f1=macro_f1,
        fnr_at_1pct_fpr=fnr_1pct,
        hallucinated_citations_pct=halluc_pct,
        tool_accuracy=tool_acc,
        average_steps=avg_steps,
        latency_s=avg_lat,
        cost_per_scan_usd=cost_per_scan,
    )


def run_ablation_suite(
    messages: list[dict[str, Any]],
    systems: Sequence[str] = ("S1", "S2", "S3", "S4"),
    trace_prefix: str = "ablation",
    config_overrides: dict[str, Any] | None = None,
) -> BaselineAblationReport:
    """Executes all 4 baselines on the dataset and compiles the comparative ablation report."""
    descriptions = {
        "S1": "Zero-Shot (No tools)",
        "S2": "Sequential (Fixed pipeline)",
        "S3": "Bare Agent (ReAct loop, no guardrails/reviewer)",
        "S4": "Full Pipeline (Guardrails + ReAct + Self-Correcting Reviewer)",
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
            run_d = r.model_dump()
            run_d["truth"] = m.get("label")
            runs.append(run_d)

        run_batch(messages, cfg, tag=f"ablation-{sys_name}", on_result=_on_res)

        # Load traces
        for r in runs:
            r_id = r.get("run_id")
            t_path = r.get("trace_path")
            if t_path and Path(t_path).exists():
                try:
                    events = [json.loads(line) for line in Path(t_path).read_text(encoding="utf-8").splitlines() if line.strip()]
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

