"""Entry points. Member 4's evaluation and the demo app only ever call these.

    result = run_scamlens({"text": "...", "channel": "sms"}, preset("S4"))
    results = run_batch(messages, preset("S3"), tag="r1")      # keeps one tool server open

Inside async code, use the ScamLens class directly:

    async with ScamLens(cfg) as lens:
        result = await lens.investigate(message)
"""
import asyncio
import uuid
from pathlib import Path

from .config import AgentConfig
from .guardrails import prepare
from .investigator import Investigator
from .llm import LLM
from .reviewer import RISK_ORDER, drop_unsupported, hard_warning_signs, review
from .schemas import RunResult, Verdict
from .tools_client import ToolClient
from .tracing import Trace


class ScamLens:
    def __init__(self, cfg: AgentConfig | None = None, llm=None, on_event=None):
        self.cfg = cfg or AgentConfig()
        self.on_event = on_event
        self.llm = llm or LLM(self.cfg)
        self.tools = ToolClient(self.cfg.mcp_command, self.cfg.tool_timeout_s)
        self.trace_dir = str(Path(self.cfg.trace_dir) / self.cfg.trace_group)

    async def __aenter__(self):
        if self.cfg.system != "S1":
            await self.tools.__aenter__()
            unknown = set(self.cfg.disabled_tools) - set(self.tools.names)
            if unknown:
                await self.tools.__aexit__(None, None, None)  # __aexit__ won't run, so stop the server here
                raise ValueError(f"disabled_tools {sorted(unknown)} are not on the tool server {self.tools.names}")
        return self

    async def __aexit__(self, *exc):
        if self.cfg.system != "S1":
            await self.tools.__aexit__(*exc)

    async def investigate(self, message: dict, run_id: str | None = None) -> RunResult:
        run_id = run_id or _new_run_id(message)
        trace = Trace(run_id, self.trace_dir, on_event=self.on_event)
        try:
            return await self._investigate(message, run_id, trace)
        except Exception as e:
            trace.log("error", where="run", error=repr(e))
            raise

    async def _investigate(self, message: dict, run_id: str, trace: Trace) -> RunResult:
        cfg = self.cfg
        trace.log("run_start", message_id=message.get("id"), channel=message.get("channel"),
                  config=cfg.model_dump(exclude={"api_key"}))

        if cfg.system == "S1":
            from .baselines import System1ZeroShot
            runner = System1ZeroShot(self.llm, cfg, trace)
            out = await runner.investigate(message, run_id)
            trace.log("final", **out.model_dump(exclude={"trace_path"}))
            return out

        if cfg.system == "S2":
            from .baselines import System2Sequential
            runner = System2Sequential(self.llm, self.tools, cfg, trace)
            out = await runner.investigate(message, run_id)
            trace.log("final", **out.model_dump(exclude={"trace_path"}))
            return out

        prepared = prepare(message, use_guardrails=cfg.use_guardrails)
        trace.log("guardrail", enabled=cfg.use_guardrails, **prepared.summary())

        inv = Investigator(self.llm, self.tools, cfg, trace, prepared)
        verdict = await inv.run()

        rounds, approved = 0, None
        if cfg.use_reviewer:
            first_verdict = verdict
            first_risk = verdict.risk
            while True:
                result = await review(verdict, inv.evidence, self.llm, cfg, trace, message=prepared.text_for_llm)
                approved = result["approved"]
                trace.log("review", round=rounds, **result)
                if approved or rounds >= cfg.max_review_rounds:
                    break
                rounds += 1
                inv.add_feedback(result["issues"])
                verdict = await inv.run(max_steps=cfg.retry_steps)
            signs = hard_warning_signs(inv.evidence)
            if RISK_ORDER[verdict.risk] < RISK_ORDER[first_risk] and signs:
                # A redraft may not talk its way below a verified warning sign (a look-alike link, say) just
                # because other links or numbers in the message are official. Keep the first draft instead,
                # whether or not the reviewer approved the lower level.
                trace.log("review_lowering_reverted", first=first_risk, last=verdict.risk, warning_signs=signs)
                verdict = first_verdict
                # The first draft is the one the reviewer sent back, so it was never approved. Marking it approved
                # would also skip drop_unsupported() below and keep any made-up evidence ids it cites.
                approved = False
            if not approved:
                verdict = drop_unsupported(verdict, inv.evidence)
                if result["risk_objection"] and rounds and verdict.risk != first_risk and verdict.risk != "unsure":
                    # The reviewer rejected the risk level of the first draft and of the one it pushed the agent
                    # to. Neither is backed, so do not keep whichever came last.
                    trace.log("review_fallback", first=first_risk, last=verdict.risk, final="unsure")
                    verdict = verdict.model_copy(update={
                        "risk": "unsure",
                        "could_not_check": verdict.could_not_check + [
                            "The checks did not settle whether this is a scam, so treat it with care."]})

        out = RunResult(
            run_id=run_id, message_id=message.get("id"), verdict=verdict,
            tool_calls=inv.calls_used, tools_used=inv.tools_used,
            llm_calls=trace.llm_calls, prompt_tokens=trace.prompt_tokens, completion_tokens=trace.completion_tokens,
            latency_s=round(trace.elapsed, 3), review_rounds=rounds, review_approved=approved,
            injection_detected=prepared.injection_detected, verdict_via=inv.verdict_via, trace_path=str(trace.path),
        )
        trace.log("final", **out.model_dump(exclude={"trace_path"}))
        return out

    async def safe_investigate(self, message: dict, run_id: str | None = None) -> RunResult:
        """Like investigate(), but one broken message can't kill a 300-message evaluation run."""
        run_id = run_id or _new_run_id(message)
        try:
            return await self.investigate(message, run_id)
        except Exception as e:  # already logged to the run's trace by investigate()
            return RunResult(
                run_id=run_id, message_id=message.get("id"),
                verdict=Verdict(risk="unsure", could_not_check=["ScamLens hit an internal error."]),
                tool_calls=0, tools_used=[], llm_calls=0, prompt_tokens=0, completion_tokens=0,
                latency_s=0.0, review_rounds=0, review_approved=None, injection_detected=False,
                trace_path=str(Path(self.trace_dir) / f"{run_id}.jsonl"), error=repr(e),
            )


def _new_run_id(message: dict) -> str:
    return f"{message.get('id', 'msg')}-{uuid.uuid4().hex[:8]}"


def run_scamlens(message: dict, cfg: AgentConfig | None = None, run_id: str | None = None, llm=None,
                 on_event=None) -> RunResult:
    async def _go():
        async with ScamLens(cfg, llm, on_event) as lens:
            return await lens.investigate(message, run_id)
    return asyncio.run(_go())


def run_batch(messages: list[dict], cfg: AgentConfig | None = None, tag: str = "r1", llm=None,
              on_event=None, on_result=None) -> list[RunResult]:
    """Run ids are '<message id>-<tag>', e.g. 'm042-r1', so repeat runs line up across systems.
    on_result(i, message, result) is called after each message, e.g. to print progress."""
    async def _go():
        async with ScamLens(cfg, llm, on_event) as lens:
            results = []
            for i, m in enumerate(messages):
                result = await lens.safe_investigate(m, run_id=f"{m.get('id', i)}-{tag}")
                results.append(result)
                if on_result:
                    on_result(i, m, result)
            return results
    return asyncio.run(_go())
