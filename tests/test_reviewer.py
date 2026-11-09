from agent.reviewer import check_citations, drop_unsupported, _parse_issues
from agent.schemas import Finding, Verdict

EVIDENCE = {"H1": {"source": "harness"}, "T1": {"source": "tool"}}


def v(risk="likely_scam", *findings):
    return Verdict(risk=risk, findings=[Finding(claim=c, evidence=e) for c, e in findings])


def test_supported_draft_passes():
    assert check_citations(v("likely_scam", ("fake link", ["T1"]), ("hidden text", ["H1"])), EVIDENCE) == []


def test_missing_and_invented_evidence_flagged():
    issues = check_citations(v("likely_scam", ("no cite", []), ("made up", ["T7"])), EVIDENCE)
    assert len(issues) == 2 and "T7" in issues[1]


def test_scam_without_findings_flagged():
    assert check_citations(v("likely_scam"), EVIDENCE)


def test_genuine_with_no_findings_is_fine():
    assert check_citations(v("likely_genuine"), EVIDENCE) == []


def test_drop_unsupported_downgrades_empty_scam_to_unsure():
    out = drop_unsupported(v("likely_scam", ("made up", ["T9"])), EVIDENCE)
    assert out.findings == [] and out.risk == "unsure"


def test_parse_reviewer_json():
    assert _parse_issues('Sure! {"issues": ["Finding 1: wrong age"]}') == ["Finding 1: wrong age"]
    assert _parse_issues('{"issues": []}') == []
    assert _parse_issues("looks good") is None


def test_parse_per_finding_judgements():
    reply = ('{"findings": [{"finding": 1, "supported": true, "reason": "T1 says look-alike"},'
             ' {"finding": 2, "supported": false, "reason": "T1 says 400 days, not 3"}],'
             ' "risk_ok": true, "risk_reason": "fake link"}')
    assert _parse_issues(reply) == ["Finding 2: T1 says 400 days, not 3"]


def test_all_supported_means_no_issues():
    assert _parse_issues('{"findings": [{"finding": 1, "supported": true, "reason": "ok"}], "risk_ok": true}') == []


def test_bad_overall_risk_is_an_issue():
    issues = _parse_issues('{"findings": [], "risk_ok": false, "risk_reason": "only urgent tone"}')
    assert issues == ["Overall risk: only urgent tone"]


# ---- the reviewer may move the risk level only where the evidence backs it -------------------------------

from agent.reviewer import _parse_review, risk_objection_allowed  # noqa: E402

GAPS_ONLY = {
    "T1": {"source": "tool", "tool": "check_sender", "result": {"ok": True, "risk": "unknown"}},
    "T2": {"source": "tool", "tool": "search_advisories", "result": {"ok": True, "match": "weak"}},
}
HARD_SIGN = {"T1": {"source": "tool", "tool": "check_link", "result": {"ok": True, "risk": "high"}}}
OFFICIAL = {"T1": {"source": "tool", "tool": "check_sender",
                   "result": {"ok": True, "risk": "low", "is_registered": True, "official_owner": "DBS"}}}
ADVISORY_ONLY = {"T1": {"source": "tool", "tool": "search_advisories", "result": {"ok": True, "match": "strong"}}}


def test_raising_the_risk_on_gaps_alone_is_ignored():
    assert risk_objection_allowed("likely_genuine", "likely_scam", GAPS_ONLY)[0] is False
    assert risk_objection_allowed("unsure", "likely_scam", GAPS_ONLY)[0] is False


def test_raising_the_risk_with_a_verified_warning_sign_is_allowed():
    assert risk_objection_allowed("likely_genuine", "likely_scam", HARD_SIGN)[0] is True
    notes = {"H1": {"source": "harness", "kind": "hidden_instruction", "text": "..."}}
    assert risk_objection_allowed("likely_genuine", "unsure", notes)[0] is True


def test_lowering_a_scam_because_the_sender_could_not_be_checked_is_ignored():
    assert risk_objection_allowed("likely_scam", "unsure", ADVISORY_ONLY)[0] is False


def test_lowering_a_scam_is_allowed_with_an_official_check_or_nothing_behind_it():
    assert risk_objection_allowed("likely_scam", "likely_genuine", {**ADVISORY_ONLY, "T2": OFFICIAL["T1"]})[0] is True
    assert risk_objection_allowed("likely_scam", "unsure", {"T1": GAPS_ONLY["T1"]})[0] is True


def test_lowering_is_ignored_while_a_check_shows_a_warning_sign():
    # Official links next to a look-alike one: the look-alike still decides it.
    mixed = {"T1": OFFICIAL["T1"], "T2": HARD_SIGN["T1"]}
    assert risk_objection_allowed("likely_scam", "likely_genuine", mixed)[0] is False
    assert risk_objection_allowed("likely_scam", "unsure", mixed)[0] is False
    assert risk_objection_allowed("unsure", "likely_genuine", HARD_SIGN)[0] is False


def test_objection_suggesting_the_drafts_own_level_is_ignored():
    assert risk_objection_allowed("likely_scam", "likely_scam", HARD_SIGN)[0] is False


def test_objection_without_a_direction_is_kept():
    assert risk_objection_allowed("likely_genuine", None, GAPS_ONLY)[0] is True


def test_parse_review_reads_suggested_risk():
    r = _parse_review('{"findings": [], "risk_ok": false, "risk_reason": "x", "suggested_risk": "unsure"}')
    assert r["risk_ok"] is False and r["suggested_risk"] == "unsure"
    assert _parse_review('{"findings": [], "risk_ok": false, "suggested_risk": "maybe"}')["suggested_risk"] is None
