import json

from agent.jsonutil import extract_json
from agent.reviewer import _parse_issues

# What Llama 3.1 replied as reviewer in a real run: valid apart from \' inside a string.
LLAMA_REVIEW = ('{\n  "findings": [\n    {"finding": 1, "supported": true, "reason": "The link \\\'contains the brand name '
                '\\\'ninjavan\\\'\\\'."},\n    {"finding": 2, "supported": false, "reason": "Not on any list."}\n  ],\n'
                '  "risk_ok": false,\n  "risk_reason": "Finding 2 is not supported."\n}')


def test_escaped_single_quotes_are_read_as_quotes():
    assert "\\'" in LLAMA_REVIEW
    data = extract_json(LLAMA_REVIEW)
    assert data["risk_ok"] is False and len(data["findings"]) == 2  # the whole object, not an inner one
    assert "'ninjavan'" in data["findings"][0]["reason"]


def test_a_reviewer_rejection_with_escaped_quotes_is_not_waved_through():
    assert _parse_issues(LLAMA_REVIEW) == ["Finding 2: Not on any list.", "Overall risk: Finding 2 is not supported."]


def test_an_escaped_backslash_before_a_quote_is_left_alone():
    text = json.dumps({"path": "C:\\'s folder"})  # a real backslash, then a quote
    assert extract_json(text) == {"path": "C:\\'s folder"}


def test_think_blocks_and_chatter_around_json_still_work():
    assert extract_json('<think>hmm {"x": 1}</think> Sure: {"risk": "unsure"} done') == {"risk": "unsure"}
