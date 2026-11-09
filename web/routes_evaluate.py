"""Agent comparisons: choose a test set, start, cancel, and load saved results."""
import re
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from agent.config import ROOT
from agent.present import tool_mode
from cluster.dataset import prepare_test_set

from . import comparison
from .state import AppState, Job, get_state

router = APIRouter(prefix="/api/evaluate")
SAMPLE = ROOT / "data" / "sample_messages.jsonl"
ID_RE = re.compile(r"^[0-9A-Za-z-]+$")
MAX_TEST_SET_BYTES = 64 * 1024 * 1024
MAX_CELLS = comparison.MAX_CELLS
MAX_TYPED = 50


class TypedMessage(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    channel: Literal["sms", "email", "chat"] = "sms"
    sender: str | None = Field(default=None, max_length=500)
    headers: str | None = Field(default=None, max_length=20_000)
    label: Literal["scam", "genuine"] | None = None  # None: compared, but not scored


class TypedTestSet(BaseModel):
    messages: list[TypedMessage] = Field(min_length=1, max_length=MAX_TYPED)


class Start(BaseModel):
    test_set_id: str
    models: list[str] = Field(min_length=1, max_length=6)
    systems: list[Literal["S1", "S2", "S3", "S4"]] = Field(min_length=1)
    repeats: int = Field(default=1, ge=1, le=10)
    disabled_tools: list[str] = []
    name: str = Field(default="", max_length=80)


class Rename(BaseModel):
    name: str = Field(max_length=80)


def _describe(state: AppState, upload_id: str, test_set: dict, skipped: list[str]) -> dict:
    messages = test_set["messages"]
    return {"id": upload_id, "name": test_set["name"], "messages": len(messages),
            "scam": sum(1 for m in messages if m.get("label") == "scam"),
            "genuine": sum(1 for m in messages if m.get("label") == "genuine"),
            "unlabelled": sum(1 for m in messages if not m.get("label")),
            "skipped": skipped[:100], "skipped_total": len(skipped),
            "warnings": comparison.test_set_warnings(messages, tool_mode(state.config()))}


@router.get("/test-sets/sample")
def sample_test_set(state: AppState = Depends(get_state)):
    messages, skipped = prepare_test_set(SAMPLE.name, SAMPLE.read_bytes())
    test_set = {"name": "Sample messages (data/sample_messages.jsonl)", "messages": messages}
    return _describe(state, state.remember_upload(test_set), test_set, skipped)


@router.post("/test-sets/typed")
def typed_test_set(body: TypedTestSet, state: AppState = Depends(get_state)):
    """Messages typed into the page. Ids are made here, because they become trace file names."""
    messages = [{"id": f"t{i}", "text": m.text, "channel": m.channel, "sender": (m.sender or "").strip() or None,
                 "headers": (m.headers or "").strip() or None if m.channel == "email" else None, "label": m.label}
                for i, m in enumerate(body.messages, 1)]
    count = len(messages)
    test_set = {"name": f"{count} typed message{'s' if count != 1 else ''}", "messages": messages}
    return _describe(state, state.remember_upload(test_set), test_set, [])


@router.post("/test-sets")
async def upload_test_set(request: Request, filename: str, state: AppState = Depends(get_state)):
    if int(request.headers.get("content-length") or 0) > MAX_TEST_SET_BYTES:
        raise HTTPException(413, "The file is too large (limit 64 MB).")
    data = await request.body()
    try:
        messages, skipped = await run_in_threadpool(prepare_test_set, filename, data)
    except Exception as e:
        raise HTTPException(400, f"Can't use this file: {e}") from e
    if not messages:
        raise HTTPException(400, "No usable rows. First problem: " + (skipped[0] if skipped else "the file is empty"))
    test_set = {"name": filename, "messages": messages}
    return _describe(state, state.remember_upload(test_set), test_set, skipped)


def _served(state: AppState, models: list[str]) -> list[dict]:
    """The chosen models as the server lists them. Refused if the server is up but doesn't offer one of them."""
    served = state.models()
    known = {m["id"]: m for m in served["models"]}
    missing = [name for name in dict.fromkeys(models) if name not in known]
    if served["reachable"] and missing:
        raise HTTPException(400, f"Not served right now: {', '.join(missing)}. The server offers "
                                 f"{', '.join(known) or 'no models'}. Serve the model on the Cluster page first.")
    return [known.get(name, {"id": name, "parent": None}) for name in models]


@router.post("/comparisons")
def start(body: Start, state: AppState = Depends(get_state)):
    if state.running("comparison"):
        raise HTTPException(409, "A comparison is already running. Cancel it or wait for it to finish.")
    if len(set(body.models)) * len(set(body.systems)) > MAX_CELLS:
        raise HTTPException(400, f"Choose at most {MAX_CELLS} model and system combinations.")
    test_set = state.upload(body.test_set_id)
    if "messages" not in test_set:
        raise HTTPException(400, "That upload is not a test set.")
    chosen = _served(state, body.models)
    cfg = state.config()
    mode = tool_mode(cfg)
    warnings = (comparison.test_set_warnings(test_set["messages"], mode)
                + comparison.training_overlap_warnings(state, test_set["messages"], chosen))
    comparison_id = comparison.new_comparison_id()
    doc = comparison.new_document(comparison_id, test_set, list(dict.fromkeys(body.models)),
                                  list(dict.fromkeys(body.systems)), body.repeats,
                                  body.disabled_tools, mode, warnings, name=body.name,
                                  settings=comparison.agent_settings(cfg))

    def work(job: Job):
        return comparison.run_comparison(job, state, doc, body.disabled_tools)

    return state.start_job("comparison", f"{len(body.models)} model(s) on {test_set['name']}", work,
                           job_id=comparison_id).summary()


@router.post("/comparisons/{comparison_id}/continue")
def continue_comparison(comparison_id: str, state: AppState = Depends(get_state)):
    """Run what a cancelled, failed or cut-off comparison didn't get to, into the same saved comparison."""
    if not ID_RE.match(comparison_id):
        raise HTTPException(400, "Not a valid comparison id.")
    if state.running("comparison"):
        raise HTTPException(409, "A comparison is already running. Cancel it or wait for it to finish.")
    doc = comparison.load_comparison(comparison_id)
    if doc is None:
        raise HTTPException(404, "No saved comparison with that id.")
    if len(doc["runs"]) >= comparison.total_runs(doc):
        raise HTTPException(400, "This comparison already has every run, so there is nothing to continue.")
    _served(state, doc["config"]["models"])
    cfg = state.config()
    if problems := comparison.continue_problems(doc, comparison.agent_settings(cfg), tool_mode(cfg)):
        raise HTTPException(409, "Can't continue this comparison: " + "; ".join(problems) + ". The new runs "
                                 "wouldn't be comparable with the finished ones. Change the settings back, or start "
                                 "a new comparison.")
    doc["status"], doc["error"] = "running", None

    def work(job: Job):
        return comparison.run_comparison(job, state, doc, doc["config"]["disabled_tools"])

    title = f"Continue {doc.get('name') or doc['created']} on {doc['test_set']['name']}"
    return state.start_job("comparison", title, work, job_id=comparison_id).summary()


def _interrupted(doc: dict, state: AppState) -> dict:
    """A file still marked running, with no job behind it, was cut off by a server restart."""
    if doc["status"] == "running" and doc["id"] not in {j.id for j in state.running("comparison")}:
        return {**doc, "status": "interrupted"}
    return doc


@router.get("/comparisons")
def saved(state: AppState = Depends(get_state)):
    return [_interrupted(doc, state) for doc in comparison.list_comparisons()]


@router.get("/comparisons/combined")
def combined(ids: str, state: AppState = Depends(get_state)):
    """Several saved comparisons on the same test set, as one comparison with a cell for each model and system."""
    chosen = list(dict.fromkeys(i.strip() for i in ids.split(",") if i.strip()))
    if not 2 <= len(chosen) <= MAX_CELLS:
        raise HTTPException(400, f"Choose 2 to {MAX_CELLS} saved comparisons.")
    if not all(ID_RE.match(i) for i in chosen):
        raise HTTPException(400, "Not a valid comparison id.")
    docs = [comparison.load_comparison(i) for i in chosen]
    if any(doc is None for doc in docs):
        raise HTTPException(404, "One of those comparisons is no longer saved.")
    try:
        return comparison.merge_comparisons([_interrupted(doc, state) for doc in docs])
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.patch("/comparisons/{comparison_id}")
def rename(comparison_id: str, body: Rename, state: AppState = Depends(get_state)):
    """Name a saved comparison, or clear its name with an empty one."""
    if not ID_RE.match(comparison_id):
        raise HTTPException(400, "Not a valid comparison id.")
    # The running job rewrites the file after every message, which would undo the new name.
    if comparison_id in {j.id for j in state.running("comparison")}:
        raise HTTPException(409, "This comparison is still running. Rename it once it finishes.")
    row = comparison.rename_comparison(comparison_id, body.name)
    if row is None:
        raise HTTPException(404, "No saved comparison with that id.")
    return _interrupted(row, state)


@router.get("/comparisons/{comparison_id}")
def load(comparison_id: str, state: AppState = Depends(get_state)):
    if not ID_RE.match(comparison_id):
        raise HTTPException(400, "Not a valid comparison id.")
    doc = comparison.load_comparison(comparison_id)
    if doc is None:
        raise HTTPException(404, "No saved comparison with that id.")
    return comparison.with_metrics(_interrupted(doc, state))
