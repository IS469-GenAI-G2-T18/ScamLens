"""The investigator agent loop: the LLM picks a tool, reads the result, and decides what to do next.

    ┌──► LLM turn ──► tool calls? ──yes──► run tools (budget-checked) ──┐
    │                    │                                             │
    │                    └── submit_verdict ──► return Verdict          │
    └──────────────────────────────────────────────────────────────────┘

Kept as a class so the reviewer can send the draft back and the SAME conversation
continues (the agent remembers what it already checked).
"""
import ast
import json
import re
from email.utils import parseaddr

from pydantic import ValidationError

from .config import AgentConfig
from .guardrails import EMAIL_RE, Prepared
from .jsonutil import extract_json
from .prompts import INVESTIGATOR_SYSTEM, JSON_FALLBACK_PROMPT, investigator_user_message, reviewer_feedback_message
from .schemas import FORCE_SUBMIT, SUBMIT_VERDICT_TOOL, Verdict
from .tools_client import ToolClient
from .tracing import Trace

DEFAULT_NEXT_STEPS = [
    "Do not click links or call numbers in the message.",
    "Contact the organisation using contact details from its official website or your card.",
    "If unsure, check on ScamShield or call the ScamShield helpline at 1799.",
]


_JSON_TYPES = {"array": list, "object": dict}


def decode_stringified(value, schema: dict | None):
    """Some models (Llama 3.1 especially) send a list or object argument as a string: "findings": "[{...}]", even
    Python-style "['a', 'b']". Decode it when the tool's schema says it should be a list or object, and only if
    it decodes to that type, so real string arguments are never touched. Works on nested items too."""
    schema = schema or {}
    expected = _JSON_TYPES.get(schema.get("type"))
    if expected and isinstance(value, str) and value.strip()[:1] in "[{":
        for parse in (json.loads, ast.literal_eval):
            try:
                decoded = parse(value)
            except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
                continue
            if isinstance(decoded, expected):
                value = decoded
                break
    if isinstance(value, list):
        return [decode_stringified(v, schema.get("items")) for v in value]
    if isinstance(value, dict):
        props = schema.get("properties", {})
        return {k: decode_stringified(v, props.get(k)) for k, v in value.items()}
    return value


def _phone_key(value: str) -> str:
    """Digits only, without Singapore's 65 country code, so "+65 9123 4567" and "91234567" match."""
    digits = re.sub(r"\D", "", value)
    return digits[2:] if len(digits) == 10 and digits.startswith("65") else digits


def _sender_keys(value: str) -> set[str]:
    """Every form of a sender that counts as the same sender: its text, its email address, its digits."""
    value = value.strip()
    keys = {value.lower()}
    address = parseaddr(value)[1]
    if "@" in address:
        keys.add(address.lower())
    if re.fullmatch(r"[+\d\s()\-]{3,}", value):
        keys.add("#" + _phone_key(value))
    return keys


def checkable_senders(prepared: Prepared) -> set[str]:
    """What check_sender may be run on: the sender shown to the user, and the numbers and email addresses the
    harness found in the message or its headers. Anything else the model passes was read off the message body
    (a brand name, an OTP) or made up, and checking it gives a result about nobody."""
    allowed: set[str] = set()
    for value in [prepared.sender or "", *prepared.phones, *prepared.emails,
                  *EMAIL_RE.findall(prepared.headers or "")]:
        if value.strip():
            allowed |= _sender_keys(value)
    return allowed


NOT_A_SHOWN_SENDER = ("check_sender only takes the sender shown to the user, or a phone number or email address "
                      "listed in the harness notes. '{sender}' is neither{why}, so skip this check.")


class Investigator:
    def __init__(self, llm, tools: ToolClient, cfg: AgentConfig, trace: Trace, prepared: Prepared):
        self.llm, self.tools, self.cfg, self.trace = llm, tools, cfg, trace
        self.tool_schemas = tools.openai_tools(exclude=cfg.disabled_tools) + [SUBMIT_VERDICT_TOOL]
        self.allowed = {s["function"]["name"] for s in self.tool_schemas}
        self.parameters = {s["function"]["name"]: s["function"].get("parameters") for s in self.tool_schemas}
        self.checkable_senders = checkable_senders(prepared)
        self.has_shown_sender = bool(prepared.sender)
        self.calls_used = 0
        self.tools_used: list[str] = []
        self.text_replies = 0
        self._cache: dict[tuple[str, str], tuple[str, dict]] = {}
        self.verdict_via: str | None = None   # tool | text_json | json_fallback | step_limit
        # Everything the agent may cite: harness notes (H1..) now, tool results (T1..) as they arrive.
        self.evidence: dict[str, dict] = {
            n.id: {"source": "harness", "kind": n.kind, "text": n.text} for n in prepared.notes
        }
        self.msgs: list[dict] = [
            {"role": "system", "content": INVESTIGATOR_SYSTEM},
            {"role": "user", "content": investigator_user_message(prepared, cfg.tool_budget)},
        ]

    @property
    def budget_left(self) -> int:
        return max(0, self.cfg.tool_budget - self.calls_used)

    def add_feedback(self, issues: list[str]) -> None:
        self.msgs.append({"role": "user", "content": reviewer_feedback_message(issues, self.budget_left)})

    async def run(self, max_steps: int | None = None) -> Verdict:
        max_steps = max_steps or self.cfg.max_steps
        for step in range(1, max_steps + 1):
            # Out of budget or on the last turn: only allow submit_verdict, and force it.
            force = self.budget_left == 0 or step == max_steps
            tools = [SUBMIT_VERDICT_TOOL] if force else self.tool_schemas
            resp = await self.llm.chat(self.msgs, tools=tools, tool_choice=FORCE_SUBMIT if force else "auto")
            self.trace.add_usage(resp.usage)
            msg = resp.choices[0].message
            tool_calls = msg.tool_calls or []

            self.trace.log("llm_call", role="investigator", step=step, forced_submit=force,
                           thought=msg.content, requested=[tc.function.name for tc in tool_calls],
                           usage=resp.usage.model_dump() if resp.usage else None)
            self.msgs.append(self._assistant_message(msg))

            if not tool_calls:
                # Some models (especially small ones, or servers that ignore tool_choice) write the
                # verdict as text instead of calling submit_verdict. Recover instead of looping.
                self.text_replies += 1
                if verdict := self._verdict_from_text(msg.content):
                    self.verdict_via = "text_json"
                    return verdict
                if force or self.calls_used > 0 or self.text_replies >= 2:
                    if verdict := await self._json_fallback():
                        return verdict
                    if force:
                        break
                self.msgs.append({"role": "user", "content": "You replied in plain text. Call a tool as a function call, "
                                                             "or call the submit_verdict function if you are done."})
                continue

            verdict = await self._handle_tool_calls(tool_calls)
            if verdict is not None:
                return verdict

        self.trace.log("error", where="investigator", error="step limit reached without a valid verdict")
        self.verdict_via = "step_limit"
        return Verdict(risk="unsure", findings=[],
                       could_not_check=["The investigation did not finish within its step limit."],
                       next_steps=DEFAULT_NEXT_STEPS)

    @staticmethod
    def _verdict_from_text(text: str | None) -> Verdict | None:
        data = extract_json(text)
        if data and "risk" in data:
            try:
                return Verdict.model_validate(data)
            except ValidationError:
                return None
        return None

    async def _json_fallback(self) -> Verdict | None:
        """One plain JSON request, without tools. Logged so Member 4 can count how often it was needed."""
        self.msgs.append({"role": "user", "content": JSON_FALLBACK_PROMPT})
        resp = await self.llm.chat(self.msgs)
        self.trace.add_usage(resp.usage)
        content = resp.choices[0].message.content
        self.msgs.append({"role": "assistant", "content": content or ""})
        verdict = self._verdict_from_text(content)
        self.trace.log("llm_call", role="investigator_json_fallback", raw=content, parsed=verdict is not None,
                       usage=resp.usage.model_dump() if resp.usage else None)
        if verdict:
            self.verdict_via = "json_fallback"
        return verdict

    async def _handle_tool_calls(self, tool_calls) -> Verdict | None:
        verdict = None
        submitted_with_others = len(tool_calls) > 1 and any(tc.function.name == "submit_verdict" for tc in tool_calls)

        for tc in tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as e:
                self._reply(tc.id, {"ok": False, "error": f"Arguments were not valid JSON ({e}). Try again."})
                continue
            args = decode_stringified(args, self.parameters.get(name) or {"type": "object"})

            if name == "submit_verdict":
                if submitted_with_others:
                    self._reply(tc.id, {"ok": False, "error": "You submitted a verdict in the same turn as other checks. "
                                                               "Read their results first, then submit."})
                    continue
                try:
                    verdict = Verdict.model_validate(args)
                    self.verdict_via = "tool"
                    self._reply(tc.id, {"ok": True, "status": "Verdict received."})
                except ValidationError as e:
                    errors = e.errors(include_url=False)[:3]
                    # Logged, so a model that keeps resubmitting the same broken verdict is visible in the trace.
                    self.trace.log("error", where="submit_verdict", error="invalid verdict", details=errors, args=args)
                    self._reply(tc.id, {"ok": False, "error": f"Invalid verdict, fix and resubmit: {errors}"})
                continue

            cache_key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if cache_key in self._cache:
                # Same check, same arguments: reuse the earlier result for free instead of spending budget.
                evidence_id, result = self._cache[cache_key]
                self.trace.log("tool_call", id=evidence_id, llm_call_id=tc.id, name=name, args=args, result=result,
                               budget_left=self.budget_left, cached=True)
                if evidence_id:
                    self._reply(tc.id, {"evidence_id": evidence_id, "note": "Already checked; same result as before.",
                                        **result})
                else:
                    # A failed check would fail again: say so, so the model stops resending it.
                    self._reply(tc.id, {"ok": False, "error": "You already ran this exact check and it failed: "
                                                              f"{result.get('error')} Do not repeat it."})
                continue

            if name not in self.allowed:
                result = {"ok": False, "error": f"Unknown or unavailable tool '{name}'."}
            elif refusal := self._refuse_sender(name, args):
                result = {"ok": False, "error": refusal}   # refused before running: costs no budget
            elif self.budget_left == 0:
                result = {"ok": False, "error": "Tool budget used up. Call submit_verdict now."}
            else:
                self.calls_used += 1
                self.tools_used.append(name)
                result = await self.tools.call(name, args)

            evidence_id = None
            if result.get("ok") and name in self.allowed:
                evidence_id = f"T{sum(1 for k in self.evidence if k.startswith('T')) + 1}"
                self.evidence[evidence_id] = {"source": "tool", "tool": name, "args": args, "result": result}
                self._cache[cache_key] = (evidence_id, result)
            elif name in self.allowed and "budget used up" not in str(result.get("error")):
                self._cache[cache_key] = (None, result)

            self.trace.log("tool_call", id=evidence_id, llm_call_id=tc.id, name=name, args=args, result=result,
                           budget_left=self.budget_left)
            self._reply(tc.id, {"evidence_id": evidence_id, **result} if evidence_id else result)

        return verdict

    def _refuse_sender(self, name: str, args: dict) -> str | None:
        """Why this check_sender call is refused, or None to run it."""
        if name != "check_sender":
            return None
        sender = str(args.get("sender") or "").strip()
        if not sender or _sender_keys(sender) & self.checkable_senders:
            return None   # empty: the tool explains that itself
        why = "" if self.has_shown_sender else " (no sender was shown for this message)"
        return NOT_A_SHOWN_SENDER.format(sender=sender[:80], why=why)

    def _reply(self, tool_call_id: str, content: dict) -> None:
        self.msgs.append({"role": "tool", "tool_call_id": tool_call_id, "content": json.dumps(content, ensure_ascii=False)})

    @staticmethod
    def _assistant_message(msg) -> dict:
        out = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            out["tool_calls"] = [
                {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        return out
