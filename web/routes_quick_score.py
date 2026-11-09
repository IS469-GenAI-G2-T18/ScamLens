"""quick_score training: BERT on the cluster, TF-IDF on the laptop, scoring against the live model, and going live."""
import time
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from cluster.client import (CLASS_WEIGHTS, GPUS, QS_LIMITS, SCHEDULERS, BertParams, ClusterError, TfidfParams,
                            _check_name)
from cluster.dataset import ClassifierDataset, _normalise_text, classifier_overlap, prepare_classifier_dataset

from . import quick_score_runs
from .routes_finetune import MAX_UPLOAD_BYTES, metrics_stream, read_all_metrics
from .state import AppState, get_state

router = APIRouter(prefix="/api/quick-score")
KINDS = ("bert", "tfidf")
PRESETS = {
    "bert": {
        "Quick test": {"epochs": 1, "lr": 5e-5, "batch_size": 32, "max_length": 128, "warmup_ratio": 0.1,
                       "weight_decay": 0.01, "scheduler": "linear", "class_weights": "balanced", "val_ratio": 0.1,
                       "hours": 1},
        "Balanced": {"epochs": 3, "lr": 2e-5, "batch_size": 16, "max_length": 128, "warmup_ratio": 0.1,
                     "weight_decay": 0.01, "scheduler": "linear", "class_weights": "balanced", "val_ratio": 0.1,
                     "hours": 2},
        "Thorough": {"epochs": 5, "lr": 3e-5, "batch_size": 16, "max_length": 192, "warmup_ratio": 0.1,
                     "weight_decay": 0.01, "scheduler": "cosine", "class_weights": "balanced", "val_ratio": 0.15,
                     "hours": 4},
    },
    "tfidf": {
        "Quick test": {"max_word_features": 2000, "max_char_features": 2000, "l2_c": 2.5, "lr": 0.25, "steps": 200,
                       "prior_blend": 0.35, "sg_weight": 5, "val_ratio": 0.2},
        "Balanced": {"max_word_features": 3500, "max_char_features": 3500, "l2_c": 2.5, "lr": 0.25, "steps": 450,
                     "prior_blend": 0.35, "sg_weight": 5, "val_ratio": 0.2},
        "Thorough": {"max_word_features": 8000, "max_char_features": 8000, "l2_c": 4, "lr": 0.2, "steps": 1200,
                     "prior_blend": 0.3, "sg_weight": 5, "val_ratio": 0.2},
    },
}


class Submit(BaseModel):
    kind: str
    name: str
    dataset_ids: list[str]
    test_dataset_id: str | None = None
    params: dict = {}


def _store():
    return quick_score_runs.store()


def _bad_request(e: Exception) -> HTTPException:
    return HTTPException(400, str(e) or repr(e))


def _dataset(state: AppState, upload_id: str) -> ClassifierDataset:
    upload = state.upload(upload_id)
    if "classifier" not in upload:
        raise HTTPException(400, "That upload was checked for the LLM, not for quick_score. Choose the file again.")
    return upload["classifier"]


def _merged(datasets: list[ClassifierDataset]) -> list[dict]:
    """Every training row once, even when two files share messages."""
    seen, rows = set(), []
    for d in datasets:
        for r in d.rows:
            if (key := _normalise_text(r["text"])) not in seen:
                seen.add(key)
                rows.append(r)
    return rows


def _jsonl(rows: list[dict]) -> bytes:
    return ClassifierDataset("merged", rows).to_jsonl()


@router.get("/options")
def options():
    return {"kinds": {
        "bert": {"limits": QS_LIMITS["bert"], "defaults": asdict(BertParams()), "presets": PRESETS["bert"]},
        "tfidf": {"limits": QS_LIMITS["tfidf"], "defaults": asdict(TfidfParams()), "presets": PRESETS["tfidf"]},
    }, "gpus": list(GPUS), "schedulers": list(SCHEDULERS), "class_weights": list(CLASS_WEIGHTS)}


@router.post("/check")
async def check(request: Request, filename: str, role: str = "train", against: str | None = None,
                state: AppState = Depends(get_state)):
    """The raw file is the request body. role=test with against=<training upload ids> warns about overlap."""
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is too large (limit 256 MB).")
    data = await request.body()
    try:
        dataset = await run_in_threadpool(prepare_classifier_dataset, filename, data)
    except Exception as e:  # csv.Error, UnicodeDecodeError and others: any file the checker can't read
        raise HTTPException(400, f"Can't use this file: {e}") from e
    warnings = list(dataset.warnings)
    if role == "test":
        warnings = [w for w in warnings if not w.startswith("Only ")]
        if len(dataset.rows) < 30:
            warnings.insert(0, f"Only {len(dataset.rows)} test rows, so the scores will have wide intervals.")
        if against:
            training = _merged([_dataset(state, i) for i in against.split(",") if i])
            if overlap := classifier_overlap(dataset.rows, training):
                warnings.insert(0, f"{overlap} of {len(dataset.rows)} test rows are also in the training data, "
                                   "so the score will look better than it really is.")
    upload_id = state.remember_upload({"classifier": dataset, "filename": filename})
    return {"id": upload_id, "filename": filename, "rows": len(dataset.rows), "counts": dataset.counts,
            "warnings": warnings, "skipped": dataset.skipped[:100], "skipped_total": len(dataset.skipped),
            "first_row": dataset.rows[0]}


@router.post("/submit")
def submit(body: Submit, state: AppState = Depends(get_state)):
    if body.kind not in KINDS:
        raise HTTPException(400, f"kind must be one of {', '.join(KINDS)}.")
    name = body.name.strip()
    _check_name(name)
    if not body.dataset_ids:
        raise HTTPException(400, "Choose at least one training file.")
    training = [_dataset(state, i) for i in body.dataset_ids]
    test = _dataset(state, body.test_dataset_id) if body.test_dataset_id else None
    rows = _merged(training)
    if len({r["label"] for r in rows}) < 2:
        raise HTTPException(400, "The training files need both scam and genuine rows.")
    store = _store()
    _check_reuse(state, store, name, body.kind)
    notes ={"files": [d.filename for d in training], "test_file": test.filename if test else None,
             "rows": len(rows)}

    if body.kind == "bert":
        params = BertParams.from_dict(body.params)
        cluster = state.require_cluster()
        job_id = cluster.start_quick_score(name, _jsonl(rows), params, _jsonl(test.rows) if test else None)
        # A stopped run that is resubmitted resumes, so it keeps the time it was first submitted.
        created = (store.meta(name) or {}).get("created") or time.time()
        store.set_meta(name, kind="bert", status="cluster", job_id=job_id, created=created, **notes)
        return {"kind": "bert", "name": name, "job_id": job_id}

    params = TfidfParams.from_dict(body.params)
    store.reset(name)  # a stopped or failed run's leftovers would mix with the new one
    store.set_meta(name, kind="tfidf", status="training", **notes)
    job = state.start_job("qs-train", f"TF-IDF {name}", lambda _job: store.train_tfidf(name, training, test, params))
    return {"kind": "tfidf", "name": name, "job_id": job.id}


def _check_reuse(state: AppState, store, name: str, kind: str) -> None:
    """A name can be used again only for a run that never produced a model.

    TF-IDF: a failed or stopped run is trained again from the start.
    BERT: a stopped cluster run resumes from its last checkpoint. The cluster refuses it if the settings or data
    changed (only the GPU and time limit may), or if the run already finished there.
    """
    meta = store.meta(name)
    if not meta:
        return
    taken = f"A quick_score run named {name!r} already exists. Choose another name."
    if meta.get("kind") != kind:
        raise HTTPException(400, f"{name!r} is a {meta.get('kind')} run. Choose another name for a {kind} run.")
    if store.has_model(name) and meta.get("status") != "failed":
        raise HTTPException(400, taken)
    if kind == "tfidf":
        if any(j.title == f"TF-IDF {name}" for j in state.running("qs-train")):
            raise HTTPException(409, f"{name!r} is still training.")
        if meta.get("status") not in ("failed", "training"):  # "training" with no job: the app restarted mid-run
            raise HTTPException(400, taken)


def _cluster_runs(state: AppState, known: set[str]) -> tuple[list[dict], str | None]:
    if state.cluster is None:
        return [], None
    try:
        return state.require_cluster().qs_runs(with_files=True, known=known), None
    except (ClusterError, HTTPException, OSError, EOFError) as e:
        return [], f"Couldn't list the cluster's quick_score runs: {getattr(e, 'detail', e)}"


@router.get("/runs")
def runs(state: AppState = Depends(get_state)):
    store = _store()
    live = store.live()
    local = {c["name"]: c for c in store.list()}
    copies = store.cluster_copies()
    remote, problem = _cluster_runs(state, copies)
    remote_by_name = {r["name"]: r for r in remote}
    for r in remote:
        if r["state"] == "FINISHED" and r["name"] not in copies:
            store.keep_cluster_copy(r["name"], r["params"], r["metrics"])
    downloading = {j.title.removeprefix("Download ") for j in state.running("qs-download")}
    training = {j.title.removeprefix("TF-IDF ") for j in state.running("qs-train")}
    out = []
    for name in sorted(set(local) | set(remote_by_name)):
        meta, run = local.get(name, {}), remote_by_name.get(name)
        kind = meta.get("kind") or "bert"
        if kind == "tfidf":
            status = meta.get("status")
            if status == "training" and name not in training:
                status = "stopped"  # the app restarted while it trained
            state_ = {"training": "TRAINING", "failed": "FAILED", "stopped": "STOPPED"}.get(status, "FINISHED")
        elif run:
            state_ = run["state"]
        else:
            state_ = "FINISHED" if meta.get("has_model") else "NOT CONNECTED"
        compare = quick_score_runs.read_json(store.candidate(name) / "eval_compare.json")
        out.append({
            "name": name, "kind": kind, "state": state_, "job": asdict(run["job"]) if run and run["job"] else None,
            "params": meta.get("params") or (run or {}).get("params")
                      or quick_score_runs.read_json(store.candidate(name) / "params.json"),
            "metrics": (run or {}).get("metrics") or quick_score_runs.read_json(store.candidate(name) / "metrics.json"),
            "files": meta.get("files"), "test_file": meta.get("test_file"), "error": meta.get("error"),
            "downloaded": bool(meta.get("has_model")), "downloading": name in downloading,
            "live": live["name"] == name, "created": meta.get("created"),
            "summary": {k: compare["candidate"][k] for k in ("accuracy", "f1", "false_positives")} if compare else None,
        })
    # Newest first. Runs only on the cluster (no laptop folder, so no time) go last, by name.
    out.sort(key=lambda r: r["name"], reverse=True)
    out.sort(key=lambda r: r["created"] or 0, reverse=True)
    return {"runs": out, "live": live, "problem": problem}


@router.get("/runs/{name}/log")
def run_log(name: str, state: AppState = Depends(get_state)):
    store = _store()
    meta = store.meta(name) or {}
    if meta.get("kind") == "tfidf" or state.cluster is None:
        return {"log": store.log(name)}
    return {"log": state.require_cluster().qs_run_log(name, lines=200)}


@router.post("/runs/{name}/cancel")
def cancel_run(name: str, state: AppState = Depends(get_state)):
    cluster = state.require_cluster()
    run = next((r for r in cluster.qs_runs() if r["name"] == name), None)
    if run is None or run["job"] is None:
        raise HTTPException(409, f"{name} is not queued or running.")
    cluster.cancel(run["job"].id)
    return {"cancelled": run["job"].id}


@router.get("/runs/{name}/metrics")
def run_metrics(name: str, state: AppState = Depends(get_state)):
    cluster = state.require_cluster()
    return read_all_metrics(lambda offset: cluster.qs_run_metrics(name, offset))


@router.get("/runs/{name}/metrics/stream")
async def stream_metrics(name: str, state: AppState = Depends(get_state)):
    state.require_cluster()

    def read(offset: int):
        cluster = state.require_cluster()
        new, next_offset = cluster.qs_run_metrics(name, offset)
        active = next((r["job"].state for r in cluster.qs_runs() if r["name"] == name and r["job"]), None)
        return new, next_offset, active

    return metrics_stream(read, state.metrics_poll_s)


@router.get("/runs/{name}/eval")
def run_eval(name: str, state: AppState = Depends(get_state)):
    """The candidate's held-out scores next to the live model's, on the same rows."""
    store = _store()
    try:
        result = quick_score_runs.read_json(store.candidate(name) / "eval.json")
    except ValueError as e:
        raise _bad_request(e) from e
    if result is None and (store.meta(name) or {}).get("kind") != "tfidf" and state.cluster is not None:
        result = state.require_cluster().qs_run_eval(name)
    if result is None:
        return {"status": "pending"}
    return store.compare(name, result)


@router.post("/runs/{name}/download")
def download(name: str, state: AppState = Depends(get_state)):
    """Copy a finished BERT model to the laptop, on a background thread (it is a few hundred MB)."""
    cluster = state.require_cluster()
    store = _store()
    folder = store.candidate(name)
    if any(j.title == f"Download {name}" for j in state.running("qs-download")):
        raise HTTPException(409, f"{name} is already downloading.")

    def work(_job):
        cluster.download_quick_score_model(name, folder)
        if params := cluster.qs_run_params(name):
            quick_score_runs.write_json(folder / "params.json", {"kind": "bert", **params})
        store.set_meta(name, kind="bert", status="ready")
        return {"name": name}

    return state.start_job("qs-download", f"Download {name}", work).summary()


@router.post("/runs/{name}/activate")
def activate(name: str):
    try:
        return _store().activate(name)
    except ValueError as e:
        raise _bad_request(e) from e


@router.delete("/runs/{name}")
def delete_run(name: str, state: AppState = Depends(get_state)):
    """Remove a run everywhere it is kept: its folder on this laptop and, for BERT, its two folders on the cluster.
    The live model is refused. An earlier live model kept for "Undo" is a separate copy, so undo still works."""
    store = _store()
    try:
        folder = store.candidate(name)
    except ValueError as e:
        raise _bad_request(e) from e
    if store.live()["name"] == name:
        raise HTTPException(409, f"{name} is the live quick_score model. Make another run live first.")
    if f"TF-IDF {name}" in {j.title for j in state.running("qs-train")}:
        raise HTTPException(409, f"{name} is still training. Wait for it to finish.")
    if f"Download {name}" in {j.title for j in state.running("qs-download")}:
        raise HTTPException(409, f"{name} is still downloading. Wait for it to finish.")
    meta = store.meta(name) or {}
    removed = []
    if meta.get("kind") != "tfidf":
        if state.cluster is None:
            # Deleting only the laptop copy would leave the run listed as soon as the cluster reconnects.
            raise HTTPException(409, "Connect on the Cluster page first, so the cluster copy is deleted too.")
        try:
            state.require_cluster().delete_quick_score_run(name)
        except ClusterError as e:
            raise HTTPException(409, str(e)) from e
        removed.append("cluster")
    if folder.exists():
        store.reset(name)
        removed.append("laptop")
    return {"deleted": name, "removed": removed}


@router.get("/live")
def live():
    return _store().live()


@router.post("/live/undo")
def undo():
    try:
        return _store().undo()
    except ValueError as e:
        raise _bad_request(e) from e
