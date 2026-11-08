"""Reviewer: makes sure every finding is backed by real evidence before the user sees it.

Layer 1 (free, deterministic): every cited evidence id must exist. This can't be fooled.
Layer 2 (one LLM call):        each claim must match what its evidence actually says.
Layer 2 only runs if layer 1 passes, so a sloppy draft costs no extra tokens.
"""
from .config import AgentConfig
from .jsonutil import extract_json
from .prompts import REVIEWER_SYSTEM, reviewer_user_message
from .schemas import Verdict
from .tracing import Trace

# Checks that say whether the sender, links or email are official. Shown to the reviewer even when uncited.
CONTEXT_TOOLS = {"check_sender", "check_link", "check_email_headers"}


def check_citations(verdict: Verdict, evidence: dict[str, dict]) -> list[str]:
    issues = []
    if verdict.risk == "likely_scam" and not verdict.findings:
        issues.append("The verdict is likely_scam but lists no findings.")
    for i, f in enumerate(verdict.findings, start=1):
        if not f.evidence:
            issues.append(f'Finding {i} ("{f.claim[:60]}") cites no evidence_id.')
        for eid in f.evidence:
            if eid not in evidence:
                issues.append(f'Finding {i} cites "{eid}", which is not a real evidence_id. Valid ids: {sorted(evidence)}.')
    return issues


def _parse_issues(text: str) -> list[str] | None:
    """Reads the reviewer's per-finding judgements and turns the failures into issue strings.
    Asking for a judgement per finding (instead of "list the issues") stops the model inventing
    issues for findings that are fine, which it did in testing."""
    data = extract_json(text)
    if not data:
        return None
    if isinstance(data.get("issues"), list):   # older/simpler format
        return [str(i) for i in data["issues"]]
    if not isinstance(data.get("findings"), list):
        return None
    issues = [f"Finding {f.get('finding', '?')}: {f.get('reason', 'not supported by its evidence')}"
              for f in data["findings"] if isinstance(f, dict) and f.get("supported") is False]
    if data.get("risk_ok") is False:
        issues.append(f"Overall risk: {data.get('risk_reason', 'not justified by the evidence')}")
    return issues


async def review(verdict: Verdict, evidence: dict[str, dict], llm, cfg: AgentConfig, trace: Trace) -> dict:
    issues = check_citations(verdict, evidence)
    layer = "citations"

    if not issues and cfg.use_llm_reviewer and verdict.findings:
        layer = "llm"
        cited_ids = {eid for f in verdict.findings for eid in f.evidence}
        cited = {eid: evidence[eid] for eid in sorted(cited_ids)}
        # Uncited sender/link/header checks too, so a draft can't hide an "official sender" result by not citing it.
        other = {eid: e for eid, e in sorted(evidence.items())
                 if eid not in cited_ids and e.get("tool") in CONTEXT_TOOLS}
        resp = await llm.chat(
            [{"role": "system", "content": REVIEWER_SYSTEM},
             {"role": "user", "content": reviewer_user_message(verdict.model_dump(), cited, other)}],
            temperature=0.0,
        )
        trace.add_usage(resp.usage)
        raw = resp.choices[0].message.content
        parsed = _parse_issues(raw)
        trace.log("llm_call", role="reviewer", raw=raw, usage=resp.usage.model_dump() if resp.usage else None)
        if parsed is None:
            # A broken reviewer reply should not block the answer; it's logged so Member 4 can count it.
            trace.log("error", where="reviewer", error="could not parse reviewer JSON; treating as approved")
        else:
            issues = parsed

    return {"approved": not issues, "issues": issues, "layer": layer}


def drop_unsupported(verdict: Verdict, evidence: dict[str, dict]) -> Verdict:
    """Last resort after the retry still fails: keep only findings whose citations are all real."""
    kept = [f for f in verdict.findings if f.evidence and all(e in evidence for e in f.evidence)]
    note = ["Some findings were removed because the reviewer could not confirm them."] if len(kept) < len(verdict.findings) else []
    risk = verdict.risk if kept or verdict.risk != "likely_scam" else "unsure"
    return verdict.model_copy(update={"findings": kept, "risk": risk, "could_not_check": verdict.could_not_check + note})
