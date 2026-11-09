"""Fine-tuning: dataset check, parameter limits, submit, runs, logs and the live metrics stream."""
import asyncio
import json
import re
from dataclasses import asdict
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from cluster.client import (GPUS, MAX_LORA_RANK, PARAM_LIMITS, SCHEDULERS, ClusterError, FinetuneParams, merge_metrics)
from cluster.dataset import count_overlap, prepare_dataset

from .comparison import quick_classification_metrics
from .routes_cluster import DEFAULT_MODEL
from .state import AppState, get_state

router = APIRouter(prefix="/api/finetune")
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
PRESETS = {
    "Quick test": {"epochs": 1, "lr": 2e-4, "batch_size": 4, "grad_accum": 1, "max_length": 512, "warmup_ratio": 0.05,
                   "weight_decay": 0.0, "scheduler": "linear", "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
                   "val_ratio": 0.1, "hours": 1},
    "Balanced": {"epochs": 3, "lr": 2e-4, "batch_size": 4, "grad_accum": 1, "max_length": 1024, "warmup_ratio": 0.05,
                 "weight_decay": 0.0, "scheduler": "linear", "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
                 "val_ratio": 0.1, "hours": 8},
    "Thorough": {"epochs": 5, "lr": 1e-4, "batch_size": 4, "grad_accum": 2, "max_length": 1024, "warmup_ratio": 0.1,
                 "weight_decay": 0.01, "scheduler": "cosine", "lora_r": 32, "lora_alpha": 64, "lora_dropout": 0.1,
                 "val_ratio": 0.1, "hours": 16},
}


class Submit(BaseModel):
    name: str
    model: str = DEFAULT_MODEL
    dataset_id: str
    test_dataset_id: str | None = None
    params: dict = {}


@router.get("/options")
def options():
    return {"limits": PARAM_LIMITS, "defaults": asdict(FinetuneParams()), "presets": PRESETS, "gpus": list(GPUS),
            "schedulers": list(SCHEDULERS), "max_lora_rank": MAX_LORA_RANK, "model": DEFAULT_MODEL}


@router.post("/check")
async def check(request: Request, filename: str, against: str | None = None, state: AppState = Depends(get_state)):
    """The raw file is the request body. against= is a training upload, to warn when this test file overlaps it."""
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is too large (limit 256 MB).")
    data = await request.body()
    try:
        prepared = await run_in_threadpool(prepare_dataset, filename, data)
    except Exception as e:  # csv.Error and others too: any file the checker can't read
        raise HTTPException(400, f"Can't use this file: {e}") from e
    warnings = list(prepared.warnings)
    if against:
        training = state.upload(against)["prepared"]
        texts = [e["messages"][1]["content"].removeprefix("MESSAGE:\n") for e in prepared.examples
                 if len(e["messages"]) == 3]
        if overlap := count_overlap(texts, training.examples):
            warnings.insert(0, f"{overlap} of {len(prepared.examples)} test rows also appear in the training data, "
                               "so the score will look better than it really is.")
        if prepared.kind == "chat":
            warnings.insert(0, "This test file is chat format, so it has no labels to score.")
    upload_id = state.remember_upload({"prepared": prepared, "filename": filename})
    suggested = re.sub(r"[^a-z0-9_-]+", "-", Path(filename).stem.lower()).strip("-_")[:41] or "finetuned"
    return {"id": upload_id, "filename": filename, "kind": prepared.kind, "examples": len(prepared.examples),
            "counts": prepared.counts, "warnings": warnings, "skipped": prepared.skipped[:100],
            "skipped_total": len(prepared.skipped), "first_example": prepared.examples[0], "suggested_name": suggested}


@router.post("/submit")
def submit(body: Submit, state: AppState = Depends(get_state)):
    cluster = state.require_cluster()
    params = FinetuneParams.from_dict(body.params)
    dataset = state.upload(body.dataset_id)["prepared"].to_jsonl()
    test = state.upload(body.test_dataset_id)["prepared"].to_jsonl() if body.test_dataset_id else None
    job_id = cluster.start_finetune(body.name.strip(), dataset, body.model.strip(), params=params, test_dataset=test)
    return {"job_id": job_id, "name": body.name.strip()}


@router.get("/runs")
def runs(state: AppState = Depends(get_state)):
    cluster = state.require_cluster()
    return [{**run, "job": asdict(run["job"]) if run["job"] else None, "params": cluster.run_params(run["name"])}
            for run in cluster.runs()]


@router.get("/runs/{name}/log")
def run_log(name: str, state: AppState = Depends(get_state)):
    return {"log": state.require_cluster().run_log(name, lines=200)}


@router.post("/runs/{name}/cancel")
def cancel_run(name: str, state: AppState = Depends(get_state)):
    cluster = state.require_cluster()
    run = next((r for r in cluster.runs() if r["name"] == name), None)
    if run is None or run["job"] is None:
        raise HTTPException(409, f"{name} is not queued or running.")
    cluster.cancel(run["job"].id)
    return {"cancelled": run["job"].id}


@router.get("/runs/{name}/metrics")
def run_metrics(name: str, state: AppState = Depends(get_state)):
    """Everything so far, for overlaying runs."""
    cluster = state.require_cluster()
    return read_all_metrics(lambda offset: cluster.run_metrics(name, offset))


def read_all_metrics(read_page) -> list[dict]:
    """Every metrics row so far. read_page(offset) -> (rows, next offset), capped per call."""
    rows, offset = [], 0
    while True:
        new, next_offset = read_page(offset)
        if next_offset == offset:
            return merge_metrics(rows)
        rows += new
        offset = next_offset


@router.get("/runs/{name}/metrics/stream")
async def stream_metrics(name: str, state: AppState = Depends(get_state)):
    """New metrics.jsonl lines, read while a chart is open. Ends once the job has stopped and nothing new is left."""
    state.require_cluster()

    def read(offset: int):
        cluster = state.require_cluster()
        new, next_offset = cluster.run_metrics(name, offset)
        active = next((r["job"].state for r in cluster.runs() if r["name"] == name and r["job"]), None)
        return new, next_offset, active

    return metrics_stream(read, state.metrics_poll_s)


def metrics_stream(read, poll_s: float) -> EventSourceResponse:
    """Stream metrics.jsonl rows as they arrive. read(offset) -> (new rows, next offset, job state or None)."""

    async def events():
        offset = 0
        while True:
            try:
                rows, offset, active = await run_in_threadpool(read, offset)
            except (ClusterError, HTTPException) as e:
                yield {"event": "problem", "data": json.dumps({"detail": getattr(e, "detail", str(e))})}
                return
            if rows:
                yield {"event": "metrics", "data": json.dumps(merge_metrics(rows))}
                continue  # there may be more, because each read is capped
            if active is None:
                yield {"event": "end", "data": "{}"}
                return
            yield {"event": "waiting", "data": json.dumps({"job_state": active})}
            await asyncio.sleep(poll_s)

    return EventSourceResponse(events(), ping=15)


@router.get("/runs/{name}/eval")
def run_eval(name: str, state: AppState = Depends(get_state)):
    result = state.require_cluster().run_eval(name)
    if result is None:
        return {"status": "pending"}
    return quick_classification_metrics(result)
