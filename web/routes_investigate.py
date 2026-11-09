"""One investigation: the page's choices, and a run whose trace events stream to the browser."""
import asyncio
import re
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from agent import run_scamlens
from agent.present import EXAMPLES, summarise, tool_mode
from agent.tools_client import ToolClient
from agent.tracing import find_trace, load_trace

from .state import AppState, Job, get_state

router = APIRouter(prefix="/api")
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class Investigation(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)
    channel: Literal["sms", "email", "chat"] = "sms"
    sender: str | None = None
    headers: str | None = None
    system: Literal["S1", "S2", "S3", "S4"] = "S4"
    use_reviewer: bool = True
    use_guardrails: bool = True
    model: str | None = None
    disabled_tools: list[str] = []


class ModelChoice(BaseModel):
    model: str


def with_summary(event: dict) -> dict:
    """Add the plain-English reading of a tool result, so the browser doesn't need its own copy of those rules."""
    data = event["data"]
    if event["type"] == "tool_call" and isinstance(data.get("result"), dict) and data["result"].get("ok"):
        try:
            headline, lines, risk = summarise(data["name"], data["result"])
            data["summary"] = {"headline": headline, "lines": lines, "risk": risk}
        except (KeyError, TypeError, ValueError, IndexError):  # a tool returned an unexpected shape; show raw JSON
            pass
    return event


@router.get("/examples")
def examples():
    return [{"label": label, "text": text, "channel": channel, "sender": sender or "", "headers": headers or ""}
            for label, (text, channel, sender, headers) in EXAMPLES.items()]


@router.get("/models")
def models(state: AppState = Depends(get_state)):
    return state.models()


@router.put("/models/selected")
def select_model(choice: ModelChoice, state: AppState = Depends(get_state)):
    state.selected_model = choice.model
    return {"selected": choice.model}


@router.get("/tools")
def tools(state: AppState = Depends(get_state)):
    """Tool names the server actually offers, so the ablation list never goes stale."""
    cfg = state.config()
    if not (names := state.tool_names()):
        async def go():
            async with ToolClient(cfg.mcp_command) as client:
                return client.names
        try:
            names = asyncio.run(go())
        except Exception:
            names = []
        state.remember_tools(names)
    return {"tools": names, "mode": tool_mode(cfg)}


@router.post("/investigate")
def investigate(body: Investigation, state: AppState = Depends(get_state)):
    model = body.model or state.models()["selected"]
    cfg = state.config(body.system, use_reviewer=body.use_reviewer, use_guardrails=body.use_guardrails,
                       disabled_tools=body.disabled_tools, model=model)
    message = {"text": body.text, "channel": body.channel, "sender": body.sender or None,
               "headers": body.headers or None}

    def work(job: Job):
        try:
            result = run_scamlens(message, cfg, on_event=lambda ev: job.emit(ev["type"], with_summary(ev)["data"], ev["t"]))
        except Exception as e:
            raise RuntimeError(f"Could not run ScamLens: {e}. Is the LLM server reachable at {cfg.base_url}?") from e
        return {**result.model_dump(), "model": cfg.model, "base_url": cfg.base_url}

    job = state.start_job("investigate", body.text[:60], work)
    return job.summary()


@router.get("/traces/{run_id}")
def trace(run_id: str, state: AppState = Depends(get_state)):
    """One saved run, for the links in the comparison's example table."""
    if not RUN_ID_RE.match(run_id) or ".." in run_id:
        raise HTTPException(400, "Not a valid run id.")
    path = find_trace(state.config().trace_dir, run_id)
    try:
        if path is None:
            raise FileNotFoundError(run_id)
        events = load_trace(str(path))
    except OSError:
        raise HTTPException(404, "That trace file is gone.") from None
    return [with_summary(e) for e in events]
