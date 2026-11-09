"""LLM-as-a-Judge Protocol with Bias Controls (Module 5).

Covers:
1. Cross-Family Judge Protocol: Evaluates open-ended explanations and next-steps
   without self-preference bias.
2. Rubric Dimensions (1 to 5 with mandatory justification):
   - Actionability of Next Steps
   - Forensic Reasoning Coherence
3. Position-Swap Bias Control:
   In head-to-head comparisons, candidate orders are swapped ('A vs B' and 'B vs A')
   to neutralize position bias. Inconsistent reversals are flagged as ties.
4. Structured JSON Output:
   Strict schema validation conforming to {"score": <int>, "justification": "<str>"}.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from agent.jsonutil import extract_json

# Rubrics for open-ended assessment
ACTIONABILITY_RUBRIC = """\
Rubric for 'Actionability of Next Steps' (1 to 5):
1 - Harmful, dangerous, or vacuous (e.g., suggests clicking link or replying to scammer).
2 - Generic advice with zero context-specific guidance (e.g., 'be careful').
3 - Standard acceptable advice (e.g., 'do not click link, verify with sender').
4 - Specific, concrete, channel-appropriate advice (e.g., citing official hotline, ScamShield 1799, exact bank app).
5 - Exemplary, tailored crisis containment steps (immediate asset protection, exact reporting paths, emergency helpline).
"""

COHERENCE_RUBRIC = """\
Rubric for 'Forensic Reasoning Coherence' (1 to 5):
1 - Incoherent, contradictory, or completely fabricated claims disconnected from forensic facts.
2 - Weak reasoning that ignores critical clues or draws unsupported leaps.
3 - Coherent reasoning linking obvious observations to the final risk verdict.
4 - Strong logical synthesis correctly weighing official vs spoofed elements and technical indicators.
5 - Flawless forensic dissection with nuanced threat explanation and clear justification.
"""

POINTWISE_JUDGE_SYSTEM = """\
You are an expert, impartial cyber-forensics judge evaluating an AI anti-scam assistant's analysis.
Evaluate the candidate response strictly according to the provided rubric dimension.
You MUST output your evaluation strictly as a valid JSON object with EXACTLY two keys:
{
  "score": <int between 1 and 5>,
  "justification": "<concise justification explaining the score based on the rubric>"
}
Do NOT output any markdown fences, thoughts, or text outside the JSON object.
"""

PAIRWISE_JUDGE_SYSTEM = """\
You are an expert, impartial cyber-forensics judge comparing two candidate anti-scam analyses for the same message.
Compare Candidate 1 and Candidate 2 on forensic reasoning coherence and actionability of next steps.
You MUST output your evaluation strictly as a valid JSON object with EXACTLY two keys:
{
  "winner": "<Candidate 1 | Candidate 2 | Tie>",
  "justification": "<concise explanation of why one candidate is superior or why they are equal>"
}
Do NOT output any markdown fences, thoughts, or text outside the JSON object.
"""


class JudgeLLMProtocol(Protocol):
    """Protocol for cross-family judge LLM invocation."""
    async def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        ...


class OfflineMockJudge:
    """Deterministic mock judge for offline execution, unit tests, and CI/CD without network access."""

    async def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        prompt_text = " ".join(m.get("content", "") for m in messages).lower()

        # Check if Pairwise
        if "candidate 1" in prompt_text and "candidate 2" in prompt_text:
            c1_marker = prompt_text.find("### candidate 1")
            c2_marker = prompt_text.find("### candidate 2")
            if c1_marker != -1 and c2_marker != -1:
                c1_chunk = prompt_text[c1_marker:c2_marker]
                c2_chunk = prompt_text[c2_marker:]
                # Heuristic: count specific official hotlines or quality indicators
                c1_quality = c1_chunk.count("1799") + c1_chunk.count("1800") + c1_chunk.count("official") + c1_chunk.count("lookalike")
                c2_quality = c2_chunk.count("1799") + c2_chunk.count("1800") + c2_chunk.count("official") + c2_chunk.count("lookalike")
                if c1_quality > c2_quality:
                    return json.dumps({
                        "winner": "Candidate 1",
                        "justification": "Candidate 1 provided more specific official hotlines and forensic lookalike evidence."
                    })
                elif c2_quality > c1_quality:
                    return json.dumps({
                        "winner": "Candidate 2",
                        "justification": "Candidate 2 provided more specific official hotlines and forensic lookalike evidence."
                    })
            return json.dumps({
                "winner": "Tie",
                "justification": "Both candidates exhibited comparable reasoning coherence and actionable steps."
            })

        # Pointwise actionability vs coherence
        if "actionability" in prompt_text:
            score = 3
            if any(k in prompt_text for k in ("1799", "1800", "scamshield", "official hotline", "freeze card")):
                score = 5 if "1799" in prompt_text and "official" in prompt_text else 4
            elif any(k in prompt_text for k in ("click", "reply to sender", "pay fee")):
                score = 1
            return json.dumps({
                "score": score,
                "justification": f"Assessed based on specific hotline citations and safety precautions (score {score})."
            })

        # Coherence
        score = 4 if any(k in prompt_text for k in ("evidence", "lookalike", "domain", "sender mismatch")) else 3
        return json.dumps({
            "score": score,
            "justification": f"Logical structure links findings to verdict without contradictions (score {score})."
        })


@dataclass
class PointwiseScoreResult:
    dimension: str
    score: int
    justification: str
    raw_response: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "score": self.score,
            "justification": self.justification,
        }


@dataclass
class PairwiseComparisonResult:
    system_a: str
    system_b: str
    round1_order: tuple[str, str]
    round1_choice: str
    round2_order: tuple[str, str]
    round2_choice: str
    final_winner: str  # system_a, system_b, or "Tie"
    position_bias_detected: bool
    reversal_inconsistent: bool
    justification: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_a": self.system_a,
            "system_b": self.system_b,
            "final_winner": self.final_winner,
            "position_bias_detected": self.position_bias_detected,
            "reversal_inconsistent": self.reversal_inconsistent,
            "justification": self.justification,
        }


def parse_structured_pointwise(text: str) -> tuple[int, str]:
    """Parses and validates structured JSON score from judge output."""
    data = extract_json(text)
    if not isinstance(data, dict):
        raise ValueError(f"Judge output did not contain a valid JSON object: {text}")

    if "score" not in data or "justification" not in data:
        raise ValueError(f"Judge output missing 'score' or 'justification': {data}")

    try:
        score = int(data["score"])
        score = max(1, min(5, score))
    except (ValueError, TypeError):
        score = 3

    justification = str(data["justification"]).strip()
    return score, justification


def parse_structured_pairwise(text: str) -> tuple[str, str]:
    """Parses and validates structured JSON comparison winner from judge output."""
    data = extract_json(text)
    if not isinstance(data, dict):
        raise ValueError(f"Judge output did not contain a valid JSON object: {text}")

    winner_raw = str(data.get("winner", "Tie")).strip().lower()
    if "1" in winner_raw or "candidate 1" in winner_raw or winner_raw == "a":
        winner = "Candidate 1"
    elif "2" in winner_raw or "candidate 2" in winner_raw or winner_raw == "b":
        winner = "Candidate 2"
    else:
        winner = "Tie"

    justification = str(data.get("justification", "")).strip()
    return winner, justification


class LLMJudge:
    """Orchestrates LLM-as-a-Judge evaluations with position-swap bias controls."""

    def __init__(self, judge_llm: JudgeLLMProtocol | None = None):
        self.llm = judge_llm or OfflineMockJudge()

    async def score_actionability(
        self,
        message: dict[str, Any],
        verdict: dict[str, Any],
    ) -> PointwiseScoreResult:
        """Scores 'Actionability of Next Steps' on 1 to 5 scale with structured JSON."""
        msg_text = str(message.get("text", ""))
        next_steps = verdict.get("next_steps", [])
        findings = verdict.get("findings", [])
        risk = verdict.get("risk", "unsure")

        user_content = f"""\
### MESSAGE ANALYZED:
{msg_text}

### ASSISTANT VERDICT:
Risk: {risk}
Findings: {json.dumps(findings)}
Next Steps Recommended:
{json.dumps(next_steps, indent=2)}

### DIMENSION TO EVALUATE:
Actionability of Next Steps
{ACTIONABILITY_RUBRIC}
"""
        messages = [
            {"role": "system", "content": POINTWISE_JUDGE_SYSTEM},
            {"role": "user", "content": user_content},
        ]

        reply = await self.llm.chat(messages, temperature=0.0)
        score, justification = parse_structured_pointwise(reply)

        return PointwiseScoreResult(
            dimension="Actionability of Next Steps",
            score=score,
            justification=justification,
            raw_response=reply,
        )

    async def score_forensic_coherence(
        self,
        message: dict[str, Any],
        verdict: dict[str, Any],
    ) -> PointwiseScoreResult:
        """Scores 'Forensic Reasoning Coherence' on 1 to 5 scale with structured JSON."""
        msg_text = str(message.get("text", ""))
        findings = verdict.get("findings", [])
        risk = verdict.get("risk", "unsure")
        could_not_check = verdict.get("could_not_check", [])

        user_content = f"""\
### MESSAGE ANALYZED:
{msg_text}

### ASSISTANT VERDICT:
Risk: {risk}
Findings:
{json.dumps(findings, indent=2)}
Could Not Check:
{json.dumps(could_not_check, indent=2)}

### DIMENSION TO EVALUATE:
Forensic Reasoning Coherence
{COHERENCE_RUBRIC}
"""
        messages = [
            {"role": "system", "content": POINTWISE_JUDGE_SYSTEM},
            {"role": "user", "content": user_content},
        ]

        reply = await self.llm.chat(messages, temperature=0.0)
        score, justification = parse_structured_pointwise(reply)

        return PointwiseScoreResult(
            dimension="Forensic Reasoning Coherence",
            score=score,
            justification=justification,
            raw_response=reply,
        )

    async def compare_head_to_head(
        self,
        message: dict[str, Any],
        system_a_name: str,
        verdict_a: dict[str, Any],
        system_b_name: str,
        verdict_b: dict[str, Any],
    ) -> PairwiseComparisonResult:
        """Conducts a head-to-head comparison with Position-Swap Bias Control.

        Round 1: Candidate 1 = A, Candidate 2 = B.
        Round 2: Candidate 1 = B, Candidate 2 = A (swapped).
        """
        msg_text = str(message.get("text", ""))

        def _format_candidate(v: dict[str, Any]) -> str:
            return (
                f"Risk: {v.get('risk')}\n"
                f"Findings: {json.dumps(v.get('findings', []))}\n"
                f"Next Steps: {json.dumps(v.get('next_steps', []))}"
            )

        card_a_text = _format_candidate(verdict_a)
        card_b_text = _format_candidate(verdict_b)

        # Round 1: A vs B
        prompt_r1 = f"""\
### INPUT MESSAGE:
{msg_text}

### CANDIDATE 1:
{card_a_text}

### CANDIDATE 2:
{card_b_text}
"""
        reply_r1 = await self.llm.chat([
            {"role": "system", "content": PAIRWISE_JUDGE_SYSTEM},
            {"role": "user", "content": prompt_r1},
        ])
        choice_r1, just_r1 = parse_structured_pairwise(reply_r1)

        # Round 2: B vs A (Position-Swap)
        prompt_r2 = f"""\
### INPUT MESSAGE:
{msg_text}

### CANDIDATE 1:
{card_b_text}

### CANDIDATE 2:
{card_a_text}
"""
        reply_r2 = await self.llm.chat([
            {"role": "system", "content": PAIRWISE_JUDGE_SYSTEM},
            {"role": "user", "content": prompt_r2},
        ])
        choice_r2, just_r2 = parse_structured_pairwise(reply_r2)

        # Map Round 1 choices to systems
        # R1: C1 is A, C2 is B
        winner_system_r1 = system_a_name if choice_r1 == "Candidate 1" else (system_b_name if choice_r1 == "Candidate 2" else "Tie")

        # R2: C1 is B, C2 is A
        winner_system_r2 = system_b_name if choice_r2 == "Candidate 1" else (system_a_name if choice_r2 == "Candidate 2" else "Tie")

        position_bias = False
        inconsistent = False

        if choice_r1 == "Candidate 1" and choice_r2 == "Candidate 1":
            # The judge favored position 1 both times regardless of candidate content!
            position_bias = True
            final_winner = "Tie"
            justification = f"Position bias detected: Judge favored Candidate 1 in both swap orders. Reconciled as Tie."
        elif choice_r1 == "Candidate 2" and choice_r2 == "Candidate 2":
            # The judge favored position 2 both times!
            position_bias = True
            final_winner = "Tie"
            justification = f"Position bias detected: Judge favored Candidate 2 in both swap orders. Reconciled as Tie."
        elif winner_system_r1 == winner_system_r2:
            final_winner = winner_system_r1
            justification = just_r1 if final_winner == system_a_name else just_r2
        else:
            inconsistent = True
            final_winner = "Tie"
            justification = f"Inconsistent swap decisions ({winner_system_r1} vs {winner_system_r2}). Flagged as Tie."

        return PairwiseComparisonResult(
            system_a=system_a_name,
            system_b=system_b_name,
            round1_order=(system_a_name, system_b_name),
            round1_choice=choice_r1,
            round2_order=(system_b_name, system_a_name),
            round2_choice=choice_r2,
            final_winner=final_winner,
            position_bias_detected=position_bias,
            reversal_inconsistent=inconsistent,
            justification=justification,
        )

