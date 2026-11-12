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


RISK_ORDER = {"likely_genuine": 0, "unsure": 1, "likely_scam": 2}
# Harness notes that are warning signs by themselves.
WARNING_NOTES = {"invisible_chars", "lookalike_letters", "punycode", "hidden_instruction"}
# Checks whose "medium"/"high" is a verified warning sign about a link, sender, email or chat.
HARD_CHECKS = {"check_link", "check_sender", "check_email_headers", "check_conversation"}


def _parse_review(text: str) -> dict | None:
    """The reviewer's reply as {"issues": per-finding failures, "risk_ok", "risk_reason", "suggested_risk"}.
    Asking for a judgement per finding (instead of "list the issues") stops the model inventing
    issues for findings that are fine, which it did in testing."""
    data = extract_json(text)
    if not data:
        return None
    if isinstance(data.get("issues"), list):   # older/simpler format
        return {"issues": [str(i) for i in data["issues"]], "risk_ok": True}
    if not isinstance(data.get("findings"), list):
        return None
    issues = [f"Finding {f.get('finding', '?')}: {f.get('reason', 'not supported by its evidence')}"
              for f in data["findings"] if isinstance(f, dict) and f.get("supported") is False]
    suggested = data.get("suggested_risk")
    return {"issues": issues, "risk_ok": data.get("risk_ok") is not False,
            "risk_reason": data.get("risk_reason") or "not justified by the evidence",
            "suggested_risk": suggested if suggested in RISK_ORDER else None}


def _parse_issues(text: str) -> list[str] | None:
    parsed = _parse_review(text)
    if parsed is None:
        return None
    risk = [] if parsed["risk_ok"] else [f"Overall risk: {parsed['risk_reason']}"]
    return parsed["issues"] + risk


def hard_warning_signs(evidence: dict[str, dict]) -> list[str]:
    """Evidence ids that show a verified warning sign: a link, sender, email or chat check with risk medium or
    high, or a harness note such as a hidden instruction. Advisory matches and quick_score are not on this list:
    they speak about the topic and wording, which the investigator has already weighed."""
    out = []
    for eid, e in evidence.items():
        if e.get("source") == "harness" and e.get("kind") in WARNING_NOTES:
            out.append(eid)
        elif e.get("tool") in HARD_CHECKS and (e.get("result") or {}).get("risk") in ("medium", "high"):
            out.append(eid)
    return out


def official_evidence(evidence: dict[str, dict]) -> list[str]:
    """Evidence ids where a check confirmed the sender, a link or the email is official."""
    out = []
    for eid, e in evidence.items():
        r = e.get("result") or {}
        if e.get("tool") in CONTEXT_TOOLS and r.get("risk") == "low" and (
                r.get("is_official") or r.get("official_owner") or r.get("is_registered") or r.get("from_is_official")):
            out.append(eid)
    return out


def scam_support(evidence: dict[str, dict]) -> list[str]:
    """Evidence a likely_scam verdict can rest on: hard warning signs, plus advisory matches (a scam request the
    advisory describes) and a high quick_score."""
    soft = [eid for eid, e in evidence.items()
            if (e.get("tool") == "search_advisories" and (e.get("result") or {}).get("match") in ("strong", "weak"))
            or (e.get("tool") == "quick_score" and (e.get("result") or {}).get("risk") == "high")]
    return hard_warning_signs(evidence) + soft


def risk_objection_allowed(draft_risk: str, suggested: str | None, evidence: dict[str, dict]) -> tuple[bool, str]:
    """May the reviewer send the draft back for its risk level? The reviewer checks support; it may move the risk
    only in a direction the evidence backs. Without that rule it pushed in both directions on gaps alone:
    "not on our list, so a warning sign" for genuine bank alerts, "the sender could not be checked" for scams."""
    if suggested is None:
        return True, "no direction given"
    if suggested == draft_risk:
        # "risk_ok": false while suggesting the draft's own level contradicts itself; sending it back only
        # invites the investigator to guess a different level.
        return False, "the reviewer suggested the draft's own risk level"
    signs = hard_warning_signs(evidence)
    if RISK_ORDER[suggested] > RISK_ORDER[draft_risk]:
        return bool(signs), f"raising the risk needs a verified warning sign ({', '.join(signs) or 'none found'})"
    if signs:
        # Scam messages often carry real links and numbers next to the fake one, so official checks elsewhere in
        # the message do not cancel a look-alike link or sender.
        return False, f"lowering the risk needs no verified warning sign ({', '.join(signs)})"
    if draft_risk == "likely_scam":
        official, support = official_evidence(evidence), scam_support(evidence)
        return bool(official or not support), ("lowering likely_scam needs a check showing an official sender, link "
                                               "or email, or no evidence for a scam at all")
    return True, "lowering unsure with no verified warning sign"


async def review(verdict: Verdict, evidence: dict[str, dict], llm, cfg: AgentConfig, trace: Trace,
                 message: str | None = None) -> dict:
    issues = check_citations(verdict, evidence)
    layer = "citations"
    risk_objection = False

    signs = hard_warning_signs(evidence)
    # A draft with no findings has nothing to check claim by claim, but its risk level still needs judging when a
    # check found a warning sign: otherwise "likely_genuine" with no findings skips review past a look-alike link.
    if not issues and cfg.use_llm_reviewer and (verdict.findings or signs):
        layer = "llm"
        cited_ids = {eid for f in verdict.findings for eid in f.evidence}
        cited = {eid: evidence[eid] for eid in sorted(cited_ids)}
        # Uncited sender/link/header checks too, so a draft can't hide an "official sender" result by not citing it,
        # and uncited warning signs, so it can't hide those either.
        other = {eid: e for eid, e in sorted(evidence.items())
                 if eid not in cited_ids and (e.get("tool") in CONTEXT_TOOLS or eid in signs)}
        resp = await llm.chat(
            [{"role": "system", "content": REVIEWER_SYSTEM},
             {"role": "user", "content": reviewer_user_message(verdict.model_dump(), cited, other, message)}],
            temperature=0.0,
        )
        trace.add_usage(resp.usage)
        raw = resp.choices[0].message.content
        parsed = _parse_review(raw)
        trace.log("llm_call", role="reviewer", raw=raw, usage=resp.usage.model_dump() if resp.usage else None)
        if parsed is None:
            # A broken reviewer reply should not block the answer; it's logged so Member 4 can count it.
            trace.log("error", where="reviewer", error="could not parse reviewer JSON; treating as approved")
        else:
            issues = parsed["issues"]
            if not parsed["risk_ok"]:
                allowed, why = risk_objection_allowed(verdict.risk, parsed["suggested_risk"], evidence)
                if allowed:
                    issues = issues + [f"Overall risk: {parsed['risk_reason']}"]
                    risk_objection = True
                else:
                    trace.log("review_risk_ignored", draft=verdict.risk, suggested=parsed["suggested_risk"],
                              reason=parsed["risk_reason"], why=why)

    return {"approved": not issues, "issues": issues, "layer": layer, "risk_objection": risk_objection}


def drop_unsupported(verdict: Verdict, evidence: dict[str, dict]) -> Verdict:
    """Last resort after the retry still fails: keep only findings whose citations are all real."""
    kept = [f for f in verdict.findings if f.evidence and all(e in evidence for e in f.evidence)]
    note = ["Some findings were removed because the reviewer could not confirm them."] if len(kept) < len(verdict.findings) else []
    risk = verdict.risk if kept or verdict.risk != "likely_scam" else "unsure"
    return verdict.model_copy(update={"findings": kept, "risk": risk, "could_not_check": verdict.could_not_check + note})
