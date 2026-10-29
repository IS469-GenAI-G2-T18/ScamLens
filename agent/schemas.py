"""The verdict format (contract with Member 4) and the submit_verdict tool the agent ends with."""
from typing import Literal

from pydantic import BaseModel, Field

Risk = Literal["likely_scam", "unsure", "likely_genuine"]


class Finding(BaseModel):
    claim: str
    evidence: list[str] = Field(default_factory=list)  # evidence ids, e.g. ["T1", "H2"]


class Verdict(BaseModel):
    risk: Risk
    findings: list[Finding] = Field(default_factory=list)
    could_not_check: list[str] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    """What run_scamlens() returns. Member 4's evaluation reads these fields."""
    run_id: str
    message_id: str | None = None
    verdict: Verdict
    tool_calls: int                  # real tool calls made (budget-counted)
    tools_used: list[str]            # names, in order
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    review_rounds: int               # times the reviewer sent the draft back
    review_approved: bool | None     # None when the reviewer is off
    injection_detected: bool
    verdict_via: str | None = None   # tool | text_json | json_fallback | step_limit
    trace_path: str
    error: str | None = None


# Hand-written (not Verdict.model_json_schema()) because open models handle a flat
# schema without $ref/$defs much more reliably.
SUBMIT_VERDICT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_verdict",
        "description": "Submit your final verdict. Call this once, after you have finished investigating.",
        "parameters": {
            "type": "object",
            "properties": {
                "risk": {"type": "string", "enum": ["likely_scam", "unsure", "likely_genuine"]},
                "findings": {
                    "type": "array",
                    "description": "Each warning sign (or reassuring fact) you found.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim": {"type": "string", "description": "One finding, in plain words."},
                            "evidence": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "evidence_ids that support this claim, e.g. [\"T1\", \"H2\"].",
                            },
                        },
                        "required": ["claim", "evidence"],
                    },
                },
                "could_not_check": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Clues you could not verify, and why.",
                },
                "next_steps": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Practical advice for the user.",
                },
            },
            "required": ["risk", "findings", "could_not_check", "next_steps"],
        },
    },
}

FORCE_SUBMIT = {"type": "function", "function": {"name": "submit_verdict"}}
