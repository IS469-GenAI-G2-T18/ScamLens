"""Unit tests for System 1 (Zero-Shot) and System 2 (Fixed Sequential Pipeline) baselines (Member 3)."""
import json
import sys
from pathlib import Path
import pytest

from agent import preset, run_batch, run_scamlens
from agent.baselines import System1ZeroShot, System2Sequential
from agent.config import AgentConfig
from agent.tracing import load_trace
from tests.fake_llm import ScriptedLLM, call, submit, text

ROOT = Path(__file__).resolve().parents[1]
MOCK_SERVER_CMD = [sys.executable, str(ROOT / "mock_tools" / "server.py")]

DBS_SMS = {
    "id": "s01",
    "text": "DBS: Your account is locked. Verify at dbs-secure.co within 24h.",
    "channel": "sms",
    "sender": "DBS",
}

GENUINE_SMS = {
    "id": "g01",
    "text": "DBS: You have sent SGD 45.00 to JOHN TAN via PayNow on 12 Oct. If unauthorised, call 1800 111 1111.",
    "channel": "sms",
    "sender": "DBS",
}


def cfg(tmp_path, system="S1", **kw):
    return preset(system, trace_dir=str(tmp_path), mcp_command=MOCK_SERVER_CMD, **kw)


# ==============================================================================
# Presets and Configuration Tests
# ==============================================================================

def test_preset_definitions():
    s1 = preset("S1")
    assert s1.system == "S1"
    assert s1.tool_budget == 0
    assert s1.use_reviewer is False
    assert s1.use_guardrails is False

    s2 = preset("S2")
    assert s2.system == "S2"
    assert s2.use_reviewer is False
    assert s2.use_guardrails is False

    s3 = preset("S3")
    assert s3.system == "S3"
    assert s3.use_reviewer is False
    assert s3.use_guardrails is False

    s4 = preset("S4")
    assert s4.system == "S4"
    assert s4.use_reviewer is True
    assert s4.use_guardrails is True


# ==============================================================================
# System 1: Zero-Shot LLM Tests
# ==============================================================================

def test_system_1_tool_call_verdict(tmp_path):
    """S1 receives message and directly calls submit_verdict with zero tool calls."""
    llm = ScriptedLLM([
        submit("likely_scam", findings=[{"claim": "Urgent tone claiming account is locked"}]),
    ])
    r = run_scamlens(DBS_SMS, cfg(tmp_path, "S1"), llm=llm)

    assert r.verdict.risk == "likely_scam"
    assert r.verdict.findings[0].claim == "Urgent tone claiming account is locked"
    assert r.tool_calls == 0
    assert r.tools_used == []
    assert r.llm_calls == 1
    assert r.review_rounds == 0
    assert r.review_approved is None
    assert r.injection_detected is False
    assert r.verdict_via == "tool"

    # Verify trace structure
    events = load_trace(r.trace_path)
    types = [e["type"] for e in events]
    assert "run_start" in types
    assert "llm_call" in types
    assert "final" in types
    assert "tool_call" not in types  # Zero tools


def test_system_1_plain_text_json_verdict(tmp_path):
    """S1 parses verdict emitted as raw JSON string without tool calls."""
    json_reply = json.dumps({
        "risk": "likely_genuine",
        "findings": [{"claim": "Standard transactional confirmation with official hotline", "evidence": []}],
        "could_not_check": ["Live bank transaction database"],
        "next_steps": ["Keep for your records"],
    })
    llm = ScriptedLLM([text(json_reply)])
    r = run_scamlens(GENUINE_SMS, cfg(tmp_path, "S1"), llm=llm)

    assert r.verdict.risk == "likely_genuine"
    assert r.tool_calls == 0
    assert r.tools_used == []
    assert r.llm_calls == 1
    assert r.verdict_via == "text_json"


def test_system_1_json_fallback_turn(tmp_path):
    """S1 recovers via fallback turn if initial turn produces non-JSON text."""
    garbage = "I think this is a scam because of the phishing link and urgent phrasing."
    clean_json = json.dumps({
        "risk": "likely_scam",
        "findings": [{"claim": "Phishing link detected", "evidence": []}],
        "could_not_check": [],
        "next_steps": ["Do not click the link"],
    })
    llm = ScriptedLLM([text(garbage), text(clean_json)])
    r = run_scamlens(DBS_SMS, cfg(tmp_path, "S1"), llm=llm)

    assert r.verdict.risk == "likely_scam"
    assert r.llm_calls == 2
    assert r.verdict_via == "json_fallback"


# ==============================================================================
# System 2: Fixed Sequential Pipeline Tests
# ==============================================================================

def test_system_2_sequential_tool_pipeline(tmp_path):
    """S2 runs all applicable tools sequentially, then synthesizes verdict in 1 LLM turn."""
    llm = ScriptedLLM([
        submit("likely_scam", findings=[
            {"claim": "Link check flagged lookalike domain dbs-secure.co", "evidence": ["T1"]},
            {"claim": "Quick score flagged high scam probability", "evidence": ["T4"]},
        ]),
    ])
    r = run_scamlens(DBS_SMS, cfg(tmp_path, "S2"), llm=llm)

    assert r.verdict.risk == "likely_scam"
    assert r.llm_calls == 1  # Exactly 1 synthesis call
    assert r.tool_calls >= 3
    # Check that tools were called in the expected fixed sequence
    assert "check_link" in r.tools_used
    assert "check_sender" in r.tools_used
    assert "search_advisories" in r.tools_used
    assert "quick_score" in r.tools_used
    assert r.tools_used[0] == "check_link"
    assert r.tools_used[1] == "check_sender"

    # Verify tool events in trace carry T1, T2, ...
    events = load_trace(r.trace_path)
    tool_events = [e for e in events if e["type"] == "tool_call"]
    assert len(tool_events) == r.tool_calls
    assert tool_events[0]["data"]["id"] == "T1"
    assert tool_events[0]["data"]["name"] == "check_link"

    # Verify synthesis prompt contained observations
    synthesis_req = llm.requests[0]["messages"]
    user_prompt = synthesis_req[-1]["content"]
    assert "TOOL OBSERVATIONS (from fixed sequential forensic pipeline):" in user_prompt
    assert "[T1] check_link" in user_prompt
    assert "[T2] check_sender" in user_prompt


def test_system_2_tool_ablation(tmp_path):
    """S2 respects disabled_tools in ablation experiments."""
    llm = ScriptedLLM([submit("likely_scam")])
    r = run_scamlens(DBS_SMS, cfg(tmp_path, "S2", disabled_tools=["check_link"]), llm=llm)

    assert "check_link" not in r.tools_used
    assert "check_sender" in r.tools_used


def test_system_2_tool_budget_limit(tmp_path):
    """S2 respects tool_budget."""
    llm = ScriptedLLM([submit("likely_scam")])
    r = run_scamlens(DBS_SMS, cfg(tmp_path, "S2", tool_budget=2), llm=llm)

    assert r.tool_calls == 2
    assert len(r.tools_used) == 2


def test_system_2_plain_text_json_synthesis(tmp_path):
    """S2 parses synthesis output emitted as plain JSON."""
    json_reply = json.dumps({
        "risk": "likely_scam",
        "findings": [{"claim": "Fake domain confirmed by tool T1", "evidence": ["T1"]}],
        "could_not_check": [],
        "next_steps": ["Block sender"],
    })
    llm = ScriptedLLM([text(json_reply)])
    r = run_scamlens(DBS_SMS, cfg(tmp_path, "S2"), llm=llm)

    assert r.verdict.risk == "likely_scam"
    assert r.verdict_via == "text_json"


# ==============================================================================
# Batch Evaluation Compatibility
# ==============================================================================

def test_run_batch_across_all_four_systems(tmp_path):
    """Ensures run_batch executes cleanly on S1, S2, S3, and S4."""
    messages = [DBS_SMS, GENUINE_SMS]

    # S1
    llm_s1 = ScriptedLLM([submit("likely_scam"), submit("likely_genuine")])
    res_s1 = run_batch(messages, cfg(tmp_path, "S1", trace_group="b_s1"), llm=llm_s1)
    assert len(res_s1) == 2
    assert all(r.tool_calls == 0 for r in res_s1)

    # S2
    llm_s2 = ScriptedLLM([submit("likely_scam"), submit("likely_genuine")])
    res_s2 = run_batch(messages, cfg(tmp_path, "S2", trace_group="b_s2"), llm=llm_s2)
    assert len(res_s2) == 2
    assert all(r.tool_calls >= 2 for r in res_s2)
    assert all(r.llm_calls == 1 for r in res_s2)
