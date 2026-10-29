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
