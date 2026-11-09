"""All the knobs for one ScamLens run.

Member 4 runs the ablation study by changing these flags, never by changing code.
"""
import json
import os
import shlex
import sys
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def _default_mcp_command() -> list[str]:
    if cmd := os.getenv("MCP_SERVER_CMD"):
        parts = shlex.split(cmd)
        # "python ..." would start whatever python is first on PATH (often one without the
        # server's packages). Use the interpreter running the agent instead.
        if parts and parts[0] in ("python", "python3"):
            parts[0] = sys.executable
        return parts
    return [sys.executable, str(ROOT / "mock_tools" / "server.py")]


class AgentConfig(BaseModel):
    # LLM (same model and settings for S1-S4, so share this with Member 3)
    base_url: str = Field(default_factory=lambda: os.getenv("LLM_BASE_URL", "http://localhost:8000/v1"))
    api_key: str = Field(default_factory=lambda: os.getenv("LLM_API_KEY", "EMPTY"))
    model: str = Field(default_factory=lambda: os.getenv("LLM_MODEL", "Qwen/Qwen3-14B"))
    temperature: float = 0.2
    seed: int | None = None
    llm_timeout_s: float = Field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_S", "120")))
    # Chat-template options sent with every request (vLLM only), e.g. {"enable_thinking": false} for Qwen3.
    # The web app sets this from the served model. With your own tunnel, set LLM_CHAT_TEMPLATE_KWARGS in .env.
    chat_template_kwargs: dict = Field(default_factory=lambda: json.loads(os.getenv("LLM_CHAT_TEMPLATE_KWARGS") or "{}"))

    # Loop limits
    tool_budget: int = 6           # max real tool calls per message (submit_verdict is free)
    max_steps: int = 10            # max LLM turns in the first investigation
    retry_steps: int = 4           # extra LLM turns allowed after the reviewer sends it back
    # Live lookups (redirects, domain registration, DNS) can take 15+ s for an unknown domain.
    tool_timeout_s: float = Field(default_factory=lambda: float(os.getenv("TOOL_TIMEOUT_S", "45")))

    # Systems and ablations: S1 (Zero-Shot), S2 (Sequential), S3 (Bare Agent), S4 (Full Pipeline)
    system: str = "S4"
    use_reviewer: bool = True      # False -> S3 / S2 / S1
    use_llm_reviewer: bool = True  # False -> reviewer only does the free citation check
    max_review_rounds: int = 1     # proposal: the draft goes back to the agent once
    use_guardrails: bool = True    # input cleaning, masking, injection fence and detector
    disabled_tools: list[str] = Field(default_factory=list)  # e.g. ["check_link"]

    # Tools and output
    mcp_command: list[str] = Field(default_factory=_default_mcp_command)
    trace_dir: str = Field(default_factory=lambda: os.getenv("SCAMLENS_TRACE_DIR") or str(ROOT / "traces"))
    trace_group: str = "investigate"  # subfolder of trace_dir: investigate, compare/<id> or smoke/<tag>


def preset(name: str, **overrides) -> AgentConfig:
    """The four systems in the project proposal and evaluation framework:
    S1: Zero-shot LLM (no tools, no guardrails, no reviewer).
    S2: Fixed sequential pipeline calling all tools + single-turn LLM synthesis.
    S3: Bare agent ReAct loop (no guardrails, no reviewer).
    S4: Full pipeline with guardrails, dynamic ReAct loop, and self-correcting reviewer.
    """
    systems = {
        "S1": dict(system="S1", use_reviewer=False, use_guardrails=False, tool_budget=0),
        "S2": dict(system="S2", use_reviewer=False, use_guardrails=False),
        "S3": dict(system="S3", use_reviewer=False, use_guardrails=False),
        "S4": dict(system="S4"),
    }
    if name not in systems:
        raise ValueError(f"Unknown system {name!r}; choose from {list(systems)}")
    return AgentConfig(**{**systems[name], **overrides})
