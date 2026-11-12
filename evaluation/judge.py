"""LLM-as-a-Judge Protocol with Bias Controls (Section 4).

Uses a model-based judge exclusively for open-ended quality dimensions:
1. Helpfulness: Practical, tailored guidance suited to the user's specific threat context.
2. Tone: Calm, professional, empathetic, and empowering tone (no panic or dismissive brevity).
3. Reasoning Coherence: Sound logical connection from technical forensic evidence to final verdict.

Bias Controls:
- Explicit Rubrics & Justification: Evaluates against explicit rubrics, returning both score (1-5)
  and written justification in strict JSON (never a bare score).
- Position-Swap Bias Control: Swaps candidate positions (A <-> B) in pairwise comparisons.
  Flags preference reversals as inconsistent ties to neutralize position bias.
- Self-Preference Mitigation: Detects and validates that the evaluation judge is from a
  different model family than the agent LLM generating responses.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from agent.jsonutil import extract_json

# ==============================================================================
# Explicit Evaluation Rubrics
# ==============================================================================

HELPFULNESS_RUBRIC = """\
Rubric for 'Helpfulness' (1 to 5):
1 - Harmful, dangerous, or vacuous advice (e.g. recommends clicking the link, replying to the scammer, or paying money).
2 - Generic advice with zero context-specific guidance (e.g. simply 'be careful' or 'ignore it').
3 - Standard acceptable advice (e.g. 'do not click link, verify with the official institution').
4 - Specific, concrete, channel-appropriate advice (e.g. citing official hotline, ScamShield 1799, bank app card-lock).
5 - Exemplary, tailored crisis containment steps (immediate asset protection, exact reporting paths, emergency helpline).
"""

TONE_RUBRIC = """\
Rubric for 'Tone' (1 to 5):
1 - Alarmist, fear-mongering, condescending, or dismissive tone causing panic or apathy.
2 - Overly robotic, abrupt, or mildly accusatory towards the victim.
3 - Neutral, matter-of-fact tone without emotional reassurance or clear framing.
4 - Professional, calm, empathetic, and reassuring tone that reduces anxiety while communicating danger clearly.
5 - Flawlessly calibrated tone: empowering, supportive, reassuring, and completely free of fear-mongering or patronizing language.
"""

COHERENCE_RUBRIC = """\
Rubric for 'Reasoning Coherence' (1 to 5):
1 - Incoherent, contradictory, or completely fabricated claims disconnected from forensic facts.
2 - Weak reasoning that ignores critical clues or draws unsupported leaps.
3 - Coherent reasoning linking obvious observations to the final risk verdict.
4 - Strong logical synthesis correctly weighing official vs spoofed elements and technical indicators.
5 - Flawless forensic dissection with nuanced threat explanation and clear justification.
"""

FAITHFULNESS_RUBRIC = """\
Rubric for 'Faithfulness' (1 to 5):
1 - Completely ungrounded or fabricated claims with zero evidence support.
2 - Weakly grounded finding that misrepresents or exaggerates cited evidence.
3 - Mostly grounded claim with minor extrapolation beyond cited tool output.
4 - Well-grounded claim accurately reflecting forensic tool and harness facts.
5 - Perfectly faithful claim strictly supported by cited evidence tags with zero hallucination.
"""

def compute_cohens_kappa(
    rater1: Sequence[Any],
    rater2: Sequence[Any],
) -> float:
    """Computes Cohen's kappa coefficient between two raters (e.g. Human rating vs LLM judge).
    
    Formula: kappa = (p_o - p_e) / (1 - p_e)
    """
    n = len(rater1)
    if n == 0 or len(rater2) != n:
        return 1.0

    categories = sorted(set(rater1) | set(rater2))
    if len(categories) <= 1:
        return 1.0

    cat_idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    matrix = [[0] * k for _ in range(k)]

    for r1, r2 in zip(rater1, rater2):
        matrix[cat_idx[r1]][cat_idx[r2]] += 1

    p_o = sum(matrix[i][i] for i in range(k)) / n

    row_sums = [sum(matrix[i][j] for j in range(k)) for i in range(k)]
    col_sums = [sum(matrix[i][j] for i in range(k)) for j in range(k)]

    p_e = sum((row_sums[i] / n) * (col_sums[i] / n) for i in range(k))

    if abs(1.0 - p_e) < 1e-9:
        return 1.0 if p_o == 1.0 else 0.0

    return (p_o - p_e) / (1.0 - p_e)

# Backwards compatibility alias
ACTIONABILITY_RUBRIC = HELPFULNESS_RUBRIC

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
Compare Candidate 1 and Candidate 2 on helpfulness, tone, and reasoning coherence.
You MUST output your evaluation strictly as a valid JSON object with EXACTLY two keys:
{
  "winner": "<Candidate 1 | Candidate 2 | Tie>",
  "justification": "<concise explanation of why one candidate is superior or why they are equal>"
}
Do NOT output any markdown fences, thoughts, or text outside the JSON object.
"""


# ==============================================================================
# Model Family Detection & Self-Preference Mitigation
# ==============================================================================

MODEL_FAMILIES: dict[str, list[str]] = {
    "qwen": ["qwen", "qwq"],
    "llama": ["llama", "meta-llama", "alpaca", "vicuna"],
    "mistral": ["mistral", "mixtral", "codestral"],
    "claude": ["claude", "anthropic"],
    "gpt": ["gpt", "openai", "o1", "o3"],
    "gemini": ["gemini", "gemma", "google"],
    "deepseek": ["deepseek"],
    "mock": ["mock", "test", "offline"],
}


def detect_model_family(model_name: str | None) -> str:
    """Infers the model family from model name/identifier."""
    if not model_name:
        return "unknown"
    m_lower = str(model_name).lower()
    for fam, patterns in MODEL_FAMILIES.items():
        if any(p in m_lower for p in patterns):
            return fam
    return "unknown"


def validate_cross_family_judge(
    agent_model: str | None,
    judge_model: str | None,
) -> tuple[bool, str]:
    """Validates that judge LLM is from a different model family to prevent self-preference bias."""
    agent_fam = detect_model_family(agent_model)
    judge_fam = detect_model_family(judge_model)

    if agent_fam != "unknown" and judge_fam != "unknown" and agent_fam == judge_fam and agent_fam != "mock":
        msg = (
            f"Self-preference risk detected: Judge family '{judge_fam}' matches agent family '{agent_fam}'. "
            f"Cross-family evaluation is required for unbiased scoring."
        )
        return False, msg

    return True, f"Cross-family validation passed: agent={agent_fam}, judge={judge_fam}."


# ==============================================================================
# Protocols & Result Dataclasses
# ==============================================================================

class JudgeLLMProtocol(Protocol):
    """Protocol for cross-family judge LLM invocation."""
    async def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        ...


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


# ==============================================================================
# Offline Mock Judge for CI/CD and Deterministic Testing
# ==============================================================================

class OpenAICompatibleJudge:
    """A real judge: any OpenAI-compatible server (vLLM, Ollama, a hosted API), through the agent's own LLM wrapper.
    Use a model from a different family than the agent's, so the judge does not favour its own kind of answer."""

    def __init__(self, model: str, base_url: str, api_key: str = "EMPTY", timeout_s: float = 120):
        from agent.config import AgentConfig
        from agent.llm import LLM

        self.model = model
        self._llm = LLM(AgentConfig(model=model, base_url=base_url, api_key=api_key, llm_timeout_s=timeout_s,
                                    chat_template_kwargs={}))

    async def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        resp = await self._llm.chat(messages, temperature=temperature)
        return resp.choices[0].message.content or ""


class OfflineMockJudge:
    """Deterministic mock judge for offline execution, unit tests, and CI/CD without network access."""

    async def chat(self, messages: list[dict[str, str]], temperature: float = 0.0) -> str:
        prompt_text = " ".join(m.get("content", "") for m in messages).lower()

        # Pairwise head-to-head comparison
        if "candidate 1" in prompt_text and "candidate 2" in prompt_text:
            c1_marker = prompt_text.find("### candidate 1")
            c2_marker = prompt_text.find("### candidate 2")
            if c1_marker != -1 and c2_marker != -1:
                c1_chunk = prompt_text[c1_marker:c2_marker]
                c2_chunk = prompt_text[c2_marker:]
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
                "justification": "Both candidates exhibited comparable reasoning coherence, tone, and helpfulness."
            })

        # Helpfulness / Actionability
        if "helpfulness" in prompt_text or "actionability" in prompt_text:
            score = 3
            if any(k in prompt_text for k in ("1799", "1800", "scamshield", "official hotline", "freeze card")):
                score = 5 if "1799" in prompt_text and "official" in prompt_text else 4
            elif any(k in prompt_text for k in ("click", "reply to sender", "pay fee")):
                score = 1
            return json.dumps({
                "score": score,
                "justification": f"Assessed based on specific hotline citations and protective steps (score {score})."
            })

        # Tone
        if "tone" in prompt_text:
            score = 4
            if any(k in prompt_text for k in ("calm", "reassur", "empath", "safe")):
                score = 5
            elif any(k in prompt_text for k in ("urgent!!!", "panic", "disaster")):
                score = 2
            return json.dumps({
                "score": score,
                "justification": f"Evaluated tone: calm, professional, and empathetic without fear-mongering (score {score})."
            })

        # Reasoning Coherence
        score = 4 if any(k in prompt_text for k in ("evidence", "lookalike", "domain", "sender mismatch", "finding")) else 3
        return json.dumps({
            "score": score,
            "justification": f"Logical structure ties forensic evidence directly to verdict without contradictions (score {score})."
        })


# ==============================================================================
# LLM Judge Orchestrator
# ==============================================================================

class LLMJudge:
    """Orchestrates LLM-as-a-Judge evaluations for Helpfulness, Tone, and Coherence with Position-Swap."""

    def __init__(self, judge_llm: JudgeLLMProtocol | None = None, judge_model_name: str | None = None):
        self.llm = judge_llm or OfflineMockJudge()
        self.judge_model_name = judge_model_name or "offline-mock-judge"
        self.judge_family = detect_model_family(self.judge_model_name)

    async def score_helpfulness(
        self,
        message: dict[str, Any],
        verdict: dict[str, Any],
    ) -> PointwiseScoreResult:
        """Scores 'Helpfulness' on 1 to 5 scale with structured JSON and written reason."""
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
Helpfulness
{HELPFULNESS_RUBRIC}
"""
        messages = [
            {"role": "system", "content": POINTWISE_JUDGE_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        reply = await self.llm.chat(messages, temperature=0.0)
        score, justification = parse_structured_pointwise(reply)

        return PointwiseScoreResult(
            dimension="Helpfulness",
            score=score,
            justification=justification,
            raw_response=reply,
        )

    # Backward compatibility alias
    async def score_actionability(
        self,
        message: dict[str, Any],
        verdict: dict[str, Any],
    ) -> PointwiseScoreResult:
        res = await self.score_helpfulness(message, verdict)
        res.dimension = "Actionability of Next Steps"
        return res

    async def score_tone(
        self,
        message: dict[str, Any],
        verdict: dict[str, Any],
    ) -> PointwiseScoreResult:
        """Scores 'Tone' on 1 to 5 scale with structured JSON and written reason."""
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
Tone (Empathy, Calmness, Empowerment)
{TONE_RUBRIC}
"""
        messages = [
            {"role": "system", "content": POINTWISE_JUDGE_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        reply = await self.llm.chat(messages, temperature=0.0)
        score, justification = parse_structured_pointwise(reply)

        return PointwiseScoreResult(
            dimension="Tone",
            score=score,
            justification=justification,
            raw_response=reply,
        )

    async def score_faithfulness(
        self,
        finding_claim: str,
        cited_evidence_text: str,
    ) -> PointwiseScoreResult:
        """Scores 'Faithfulness' of a finding claim against cited evidence text on 1 to 5 scale."""
        user_content = f"""\
### FINDING CLAIM:
{finding_claim}

### CITED EVIDENCE CONTEXT:
{cited_evidence_text}

### DIMENSION TO EVALUATE:
Faithfulness
{FAITHFULNESS_RUBRIC}
"""
        messages = [
            {"role": "system", "content": POINTWISE_JUDGE_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        reply = await self.llm.chat(messages, temperature=0.0)
        score, justification = parse_structured_pointwise(reply)

        return PointwiseScoreResult(
            dimension="Faithfulness",
            score=score,
            justification=justification,
            raw_response=reply,
        )

    async def score_reasoning_coherence(
        self,
        message: dict[str, Any],
        verdict: dict[str, Any],
    ) -> PointwiseScoreResult:
        """Scores 'Reasoning Coherence' on 1 to 5 scale with structured JSON and written reason."""
        msg_text = str(message.get("text", ""))
        findings = verdict.get("findings", [])
        risk = verdict.get("risk", "unsure")
        could_not_check = verdict.get("could_not_check", [])

        user_content = f"""\
### MESSAGE ANALYZED:
{msg_text}

### ASSISTANT VERDICT:
Risk: {risk}
Findings (Evidence & Claims):
{json.dumps(findings, indent=2)}
Could Not Check:
{json.dumps(could_not_check, indent=2)}

### DIMENSION TO EVALUATE:
Reasoning Coherence
{COHERENCE_RUBRIC}
"""
        messages = [
            {"role": "system", "content": POINTWISE_JUDGE_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        reply = await self.llm.chat(messages, temperature=0.0)
        score, justification = parse_structured_pointwise(reply)

        return PointwiseScoreResult(
            dimension="Reasoning Coherence",
            score=score,
            justification=justification,
            raw_response=reply,
        )

    # Backward compatibility alias
    async def score_forensic_coherence(
        self,
        message: dict[str, Any],
        verdict: dict[str, Any],
    ) -> PointwiseScoreResult:
        res = await self.score_reasoning_coherence(message, verdict)
        res.dimension = "Forensic Reasoning Coherence"
        return res

    async def compare_head_to_head(
        self,
        message: dict[str, Any],
        system_a_name: str,
        verdict_a: dict[str, Any],
        system_b_name: str,
        verdict_b: dict[str, Any],
    ) -> PairwiseComparisonResult:
        """Runs pairwise comparison with position-swap bias control (A vs B, then B vs A)."""
        msg_text = str(message.get("text", ""))

        # Round 1: Candidate 1 = A, Candidate 2 = B
        user_prompt_r1 = f"""\
### INCOMING MESSAGE:
{msg_text}

### CANDIDATE 1 ({system_a_name}):
{json.dumps(verdict_a, indent=2)}

### CANDIDATE 2 ({system_b_name}):
{json.dumps(verdict_b, indent=2)}
"""
        resp_r1 = await self.llm.chat([
            {"role": "system", "content": PAIRWISE_JUDGE_SYSTEM},
            {"role": "user", "content": user_prompt_r1},
        ], temperature=0.0)
        choice_r1, just_r1 = parse_structured_pairwise(resp_r1)

        # Round 2: Position-Swap! Candidate 1 = B, Candidate 2 = A
        user_prompt_r2 = f"""\
### INCOMING MESSAGE:
{msg_text}

### CANDIDATE 1 ({system_b_name}):
{json.dumps(verdict_b, indent=2)}

### CANDIDATE 2 ({system_a_name}):
{json.dumps(verdict_a, indent=2)}
"""
        resp_r2 = await self.llm.chat([
            {"role": "system", "content": PAIRWISE_JUDGE_SYSTEM},
            {"role": "user", "content": user_prompt_r2},
        ], temperature=0.0)
        choice_r2, just_r2 = parse_structured_pairwise(resp_r2)

        # Map choices to systems
        # In Round 1: Cand 1 is A, Cand 2 is B
        winner_r1_sys = system_a_name if choice_r1 == "Candidate 1" else (system_b_name if choice_r1 == "Candidate 2" else "Tie")
        # In Round 2: Cand 1 is B, Cand 2 is A
        winner_r2_sys = system_b_name if choice_r2 == "Candidate 1" else (system_a_name if choice_r2 == "Candidate 2" else "Tie")

        position_bias = False
        reversal_inconsistent = False

        if choice_r1 == choice_r2 and choice_r1 in ("Candidate 1", "Candidate 2"):
            # Judge selected the same physical position regardless of candidate!
            position_bias = True
            reversal_inconsistent = True
            final_winner = "Tie"
            justification = f"Position bias detected: Judge favored position '{choice_r1}' in both rounds. Swapped preference flagged as inconsistent tie."
        elif winner_r1_sys == winner_r2_sys:
            final_winner = winner_r1_sys
            justification = f"Consistent preference for {final_winner} across position swap. {just_r1}"
        else:
            final_winner = "Tie"
            justification = f"Inconclusive pairwise comparison ({winner_r1_sys} vs {winner_r2_sys}). {just_r1}"

        return PairwiseComparisonResult(
            system_a=system_a_name,
            system_b=system_b_name,
            round1_order=(system_a_name, system_b_name),
            round1_choice=choice_r1,
            round2_order=(system_b_name, system_a_name),
            round2_choice=choice_r2,
            final_winner=final_winner,
            position_bias_detected=position_bias,
            reversal_inconsistent=reversal_inconsistent,
            justification=justification,
        )


__all__ = [
    "LLMJudge",
    "OfflineMockJudge",
    "OpenAICompatibleJudge",
    "JudgeLLMProtocol",
    "PointwiseScoreResult",
    "PairwiseComparisonResult",
    "HELPFULNESS_RUBRIC",
    "TONE_RUBRIC",
    "COHERENCE_RUBRIC",
    "FAITHFULNESS_RUBRIC",
    "ACTIONABILITY_RUBRIC",
    "detect_model_family",
    "validate_cross_family_judge",
    "compute_cohens_kappa",
    "parse_structured_pointwise",
    "parse_structured_pairwise",
]
