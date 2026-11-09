"""Baseline system implementations for comparative evaluation (Member 3).

- System 1 (S1): Zero-Shot LLM
  Direct inference with no forensic tools, no guardrails, and no reviewer.
  Measures raw model classification and knowledge retrieval out of the box.

- System 2 (S2): Fixed Sequential Pipeline
  A non-agentic pipeline that executes all applicable forensic tools in a fixed
  deterministic sequence, then prompts the LLM once to synthesize the findings.
  Isolates dynamic agentic tool selection (S3/S4) from static pipeline tool use.
"""
from __future__ import annotations

import json
from typing import Any
from pydantic import ValidationError

from .config import AgentConfig
from .guardrails import prepare
from .investigator import decode_stringified
from .jsonutil import extract_json
from .prompts import JSON_FALLBACK_PROMPT
from .schemas import FORCE_SUBMIT, SUBMIT_VERDICT_TOOL, RunResult, Verdict
from .tools_client import ToolClient
from .tracing import Trace

DEFAULT_NEXT_STEPS = [
    "Do not click links or call numbers in the message.",
    "Contact the organisation using official contact details from its verified website.",
    "If unsure, verify on ScamShield or contact the ScamShield helpline at 1799.",
]

SYSTEM_1_SYSTEM_PROMPT = """\
You are ScamLens Baseline S1, an AI scam detector that evaluates messages using only zero-shot reasoning without external tools.

Analyze the given message and determine whether it is a scam.
Look for:
- Phishing tactics: fake alerts, artificial urgency, requests to verify credentials or click links.
- Impersonation: claiming to be a bank, government agency, telco, delivery service, or friend/family member.
- Advance fee or task lures: requests for payment to unlock prizes, parcels, jobs, or frozen accounts.

DECIDING:
- likely_scam: The message exhibits clear scam or phishing indicators.
- likely_genuine: The message appears to be normal, legitimate communication without suspicious red flags.
- unsure: Ambiguous or insufficient information to decide.

FINISHING:
Call the submit_verdict tool (or output JSON) with:
- risk: "likely_scam", "unsure", or "likely_genuine"
- findings: list of claims explaining your reasoning (evidence list can be empty)
- could_not_check: list of aspects you could not verify without tools (e.g. domain WHOIS, official sender registration)
- next_steps: practical user advice
"""

SYSTEM_2_SYSTEM_PROMPT = """\
You are ScamLens Baseline S2, an anti-scam verdict synthesizer operating on top of a fixed sequential forensic pipeline.
All forensic checks have already been executed for you. You do not call any investigation tools.

Evaluate the message and all tool observations below to determine if the message is a scam:
- likely_scam: At least one tool revealed a verified warning sign (e.g. look-alike link, very new domain, sender mismatch, high quick_score, strong advisory match with scam indicators).
- likely_genuine: Tools found official domains/senders and no verified warning signs.
- unsure: Mixed evidence, inconclusive checks, or key clues could not be verified.

FINISHING:
Call the submit_verdict tool (or output JSON) with:
- risk: "likely_scam", "unsure", or "likely_genuine"
- findings: list of claims. In each claim's evidence list, cite the supporting tool evidence ID (e.g. ["T1", "T2"]).
- could_not_check: list of gaps (clues that could not be verified or tools that returned errors).
- next_steps: practical user advice.
"""


def _verdict_from_text(content: str | None) -> Verdict | None:
    """Attempt to parse a Verdict from text/JSON content."""
    if not content:
        return None
    data = extract_json(content)
    if isinstance(data, dict):
        try:
            return Verdict.model_validate(data)
        except ValidationError:
            return None
    return None


async def _parse_verdict_or_fallback(
    resp,
    llm,
    msgs: list[dict],
    trace: Trace,
    role_name: str,
) -> tuple[Verdict, str]:
    """Extract verdict from LLM response via submit_verdict tool call, text JSON, or fallback."""
    choice = resp.choices[0]
    content = choice.message.content or ""
    tool_calls = choice.message.tool_calls or []

    for tc in tool_calls:
        if tc.function.name == "submit_verdict":
            try:
                args = json.loads(tc.function.arguments or "{}")
                args = decode_stringified(args, SUBMIT_VERDICT_TOOL["function"].get("parameters"))
                verdict = Verdict.model_validate(args)
                trace.log("llm_call", role=role_name, raw=tc.function.arguments, parsed=True,
                          usage=resp.usage.model_dump() if resp.usage else None)
                return verdict, "tool"
            except (json.JSONDecodeError, ValidationError) as e:
                trace.log("error", where="submit_verdict", error=str(e), raw=tc.function.arguments)

    # If no valid submit_verdict tool call, check if the LLM outputted raw text/JSON
    verdict = _verdict_from_text(content)
    if verdict:
        trace.log("llm_call", role=role_name, raw=content, parsed=True,
                  usage=resp.usage.model_dump() if resp.usage else None)
        return verdict, "text_json"

    # Single fallback turn requesting clean JSON
    trace.log("llm_call", role=role_name, raw=content, parsed=False,
              usage=resp.usage.model_dump() if resp.usage else None)
    msgs.append({"role": "assistant", "content": content})
    msgs.append({"role": "user", "content": JSON_FALLBACK_PROMPT})

    fb_resp = await llm.chat(msgs)
    trace.add_usage(fb_resp.usage)
    fb_content = fb_resp.choices[0].message.content or ""
    msgs.append({"role": "assistant", "content": fb_content})

    fb_verdict = _verdict_from_text(fb_content)
    trace.log("llm_call", role=f"{role_name}_json_fallback", raw=fb_content, parsed=fb_verdict is not None,
              usage=fb_resp.usage.model_dump() if fb_resp.usage else None)
    if fb_verdict:
        return fb_verdict, "json_fallback"

    # Ultimate safe fallback
    return Verdict(
        risk="unsure",
        findings=[],
        could_not_check=["LLM did not return a valid verdict schema."],
        next_steps=DEFAULT_NEXT_STEPS,
    ), "fallback"


class System1ZeroShot:
    """Baseline 1: Zero-shot LLM classification without forensic tools or guardrails."""

    def __init__(self, llm, cfg: AgentConfig, trace: Trace):
        self.llm = llm
        self.cfg = cfg
        self.trace = trace

    async def investigate(self, message: dict, run_id: str) -> RunResult:
        user_lines = [f"Channel: {message.get('channel', 'sms')}"]
        if message.get("sender"):
            user_lines.append(f"Sender shown to the user: {message.get('sender')}")
        user_lines += ["", "MESSAGE:", message.get("text", "")]
        if message.get("headers"):
            user_lines += ["", "EMAIL HEADERS:", message.get("headers")]

        msgs = [
            {"role": "system", "content": SYSTEM_1_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(user_lines)},
        ]

        resp = await self.llm.chat(
            msgs,
            tools=[SUBMIT_VERDICT_TOOL],
            tool_choice=FORCE_SUBMIT,
        )
        self.trace.add_usage(resp.usage)

        verdict, verdict_via = await _parse_verdict_or_fallback(
            resp, self.llm, msgs, self.trace, role_name="baseline_s1"
        )
        if not verdict.next_steps:
            verdict.next_steps = list(DEFAULT_NEXT_STEPS)

        return RunResult(
            run_id=run_id,
            message_id=message.get("id"),
            verdict=verdict,
            tool_calls=0,
            tools_used=[],
            llm_calls=self.trace.llm_calls,
            prompt_tokens=self.trace.prompt_tokens,
            completion_tokens=self.trace.completion_tokens,
            latency_s=round(self.trace.elapsed, 3),
            review_rounds=0,
            review_approved=None,
            injection_detected=False,
            verdict_via=verdict_via,
            trace_path=str(self.trace.path),
        )


class System2Sequential:
    """Baseline 2: Fixed sequential pipeline calling all applicable tools followed by 1 synthesis turn."""

    def __init__(self, llm, tools: ToolClient, cfg: AgentConfig, trace: Trace):
        self.llm = llm
        self.tools = tools
        self.cfg = cfg
        self.trace = trace

    async def investigate(self, message: dict, run_id: str) -> RunResult:
        # Extract clues without applying masking or adversarial prompt fences
        prepared = prepare(message, use_guardrails=False)
        available = set(self.tools.names) - set(self.cfg.disabled_tools)

        calls_used = 0
        tools_used: list[str] = []
        evidence: dict[str, dict[str, Any]] = {}
        budget = self.cfg.tool_budget

        async def _run_tool(name: str, args: dict):
            nonlocal calls_used
            if calls_used >= budget or name not in available:
                return
            calls_used += 1
            tools_used.append(name)
            result = await self.tools.call(name, args)
            eid = f"T{calls_used}"
            evidence[eid] = {"source": "tool", "tool": name, "args": args, "result": result}
            self.trace.log(
                "tool_call",
                id=eid,
                name=name,
                args=args,
                result=result,
                budget_left=max(0, budget - calls_used),
            )

        # 1. Links check (up to first 2 URLs)
        for url in prepared.urls[:2]:
            if calls_used < budget and "check_link" in available:
                await _run_tool("check_link", {"url": url})

        # 2. Sender check
        if prepared.sender and calls_used < budget and "check_sender" in available:
            await _run_tool("check_sender", {"sender": prepared.sender, "channel": prepared.channel})

        # 3. Email headers check
        if prepared.headers and calls_used < budget and "check_email_headers" in available:
            await _run_tool("check_email_headers", {"headers": prepared.headers})

        # 4. Conversation check for multi-line / chat messages
        if ("\n" in prepared.text_for_llm or prepared.channel == "chat") and calls_used < budget and "check_conversation" in available:
            await _run_tool("check_conversation", {"text": prepared.text_for_llm})

        # 5. Advisory search (RAG)
        if calls_used < budget and "search_advisories" in available:
            await _run_tool("search_advisories", {"query": prepared.text_for_llm[:200], "k": 3})

        # 6. Quick score classifier
        if calls_used < budget and "quick_score" in available:
            await _run_tool("quick_score", {"text": prepared.text_for_llm})

        # Construct single synthesis prompt
        obs_lines = []
        for eid, item in evidence.items():
            t_name = item["tool"]
            t_args = json.dumps(item["args"], ensure_ascii=False)
            t_res = json.dumps(item["result"], ensure_ascii=False)
            obs_lines.append(f"- [{eid}] {t_name}({t_args}) -> {t_res}")

        if not obs_lines:
            obs_lines.append("- (No tools were executed)")

        user_lines = [
            f"Channel: {prepared.channel}",
        ]
        if prepared.sender:
            user_lines.append(f"Sender shown to the user: {prepared.sender}")
        user_lines += [
            "",
            "MESSAGE:",
            prepared.text_for_llm,
        ]
        if prepared.headers:
            user_lines += ["", "EMAIL HEADERS:", prepared.headers]
        user_lines += [
            "",
            "TOOL OBSERVATIONS (from fixed sequential forensic pipeline):",
            *obs_lines,
            "",
            "Synthesize these tool observations into a final verdict.",
        ]

        msgs = [
            {"role": "system", "content": SYSTEM_2_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(user_lines)},
        ]

        resp = await self.llm.chat(
            msgs,
            tools=[SUBMIT_VERDICT_TOOL],
            tool_choice=FORCE_SUBMIT,
        )
        self.trace.add_usage(resp.usage)

        verdict, verdict_via = await _parse_verdict_or_fallback(
            resp, self.llm, msgs, self.trace, role_name="baseline_s2"
        )
        if not verdict.next_steps:
            verdict.next_steps = list(DEFAULT_NEXT_STEPS)

        return RunResult(
            run_id=run_id,
            message_id=message.get("id"),
            verdict=verdict,
            tool_calls=calls_used,
            tools_used=tools_used,
            llm_calls=self.trace.llm_calls,
            prompt_tokens=self.trace.prompt_tokens,
            completion_tokens=self.trace.completion_tokens,
            latency_s=round(self.trace.elapsed, 3),
            review_rounds=0,
            review_approved=None,
            injection_detected=False,
            verdict_via=verdict_via,
            trace_path=str(self.trace.path),
        )

