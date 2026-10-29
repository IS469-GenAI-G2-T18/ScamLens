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
