"""Scores models: the quick classification from the GPU job, and full agent comparisons through run_batch.

Scoring follows CONTRACTS.md: unsure counts as not scam for the scam metrics.
A run that crashed has no verdict, so it is left out of the scores and counted separately.
A message without a label is still compared across models, but only labelled messages are scored.
"""
import json
import math
import os
import time
import uuid
from collections import Counter
from pathlib import Path

from agent import run_batch
from agent.config import ROOT, AgentConfig
from agent.present import snapshot_exists, tool_mode
from agent.scorecard import calculate_scorecard
from agent.tracing import find_trace, load_trace
from cluster.dataset import count_overlap

from .state import AppState, Job, JobCancelled

RESULTS_DIR = Path(os.getenv("SCAMLENS_RESULTS_DIR") or ROOT / "results" / "comparisons")
MIN_TEST_SET = 30
MAX_CELLS = 8  # the charts have 8 distinct series colors
RISKS = ("likely_scam", "unsure", "likely_genuine")
# Settings that change how an investigation goes. A continued comparison must run with the same ones, or its
# scores would mix two setups. The server address, key and chat options follow the served model instead.
AGENT_SETTINGS = ("temperature", "seed", "llm_timeout_s", "tool_budget", "max_steps", "retry_steps",
                  "tool_timeout_s", "use_llm_reviewer", "max_review_rounds")


def wilson(rate: float, n: float, z: float = 1.96) -> tuple[float, float] | None:
    """95% interval for a rate measured on n items. Stays sensible for small n and rates near 0 or 1."""
    if n <= 0:
        return None
    denominator = 1 + z * z / n
    centre = (rate + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _rate(hits: int, total: int, repeats: int = 1) -> dict:
    """Repeats of one message aren't new evidence, so the interval uses the number of distinct items."""
    if total == 0:
        return {"value": None, "low": None, "high": None, "n": 0}
    n = total / repeats
    low, high = wilson(hits / total, n)
    return {"value": hits / total, "low": low, "high": high, "n": n}


def scam_metrics(pairs: list[tuple[str, str | None]], repeats: int = 1) -> dict:
    """pairs are (truth "scam" or "genuine", answer). Only likely_scam counts as saying scam.

    An unreadable answer (None) from the quick classification counts as not scam, like unsure, but is never correct.
    """
    n = len(pairs)
    tp = sum(1 for truth, said in pairs if truth == "scam" and said == "likely_scam")
    fp = sum(1 for truth, said in pairs if truth == "genuine" and said == "likely_scam")
    fn = sum(1 for truth, said in pairs if truth == "scam" and said != "likely_scam")
    unreadable = sum(1 for _, said in pairs if said is None)
    correct = tp + sum(1 for truth, said in pairs if truth == "genuine" and said not in ("likely_scam", None))
    denominator = 2 * tp + fp + fn
    return {"n": n, "accuracy": _rate(correct, n, repeats), "precision": _rate(tp, tp + fp, repeats),
            "recall": _rate(tp, tp + fn, repeats), "f1": 2 * tp / denominator if denominator else None,
            "unreadable": unreadable, "confusion": {
                truth: {str(said) if said else "unreadable": count for (t, said), count in Counter(pairs).items()
                        if t == truth} for truth in ("scam", "genuine")}}


def quick_classification_metrics(result: dict) -> dict:
    """Turn the answers in eval.json into the page's numbers."""
    if result.get("status") != "ok":
        return result
    rows = result["rows"]
    truth = {"likely_scam": "scam", "likely_genuine": "genuine"}
    warnings = []
    if len(rows) < MIN_TEST_SET:
        warnings.append(f"Only {len(rows)} rows were scored, so the intervals are wide. Use {MIN_TEST_SET} or more.")
    if result.get("total_rows", len(rows)) > len(rows):
        warnings.append(f"Scored {len(rows)} of {result['total_rows']} rows to keep the GPU job short.")
    return {**result, "warnings": warnings, "models": {
        name: scam_metrics([(truth[r["label"]], r[name]) for r in rows]) for name in ("base", "adapter")}}


# ---- agent comparison --------------------------------------------------------------

def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def cell_metrics(runs: list[dict], labels: dict[str, str | None], repeats: int) -> dict:
    """Every number for one model and system. Cost and behaviour use every finished run; scores need a label."""
    finished = [r for r in runs if not r["error"]]
    scored = [r for r in finished if labels.get(r["message_id"])]
    approvals = [r["review_approved"] for r in finished if r["review_approved"] is not None]
    per_repeat = []
    for k in sorted({r["repeat"] for r in scored}):
        pairs = [(labels[r["message_id"]], r["risk"]) for r in scored if r["repeat"] == k]
        per_repeat.append(scam_metrics(pairs)["accuracy"]["value"])
    return {
        "runs": len(runs), "errors": len(runs) - len(finished), "finished": len(finished),
        **scam_metrics([(labels[r["message_id"]], r["risk"]) for r in scored], repeats),
        "accuracy_per_repeat": per_repeat,
        "tool_calls": _mean([r["tool_calls"] for r in finished]),
        "tokens": _mean([r["prompt_tokens"] + r["completion_tokens"] for r in finished]),
        "latency_s": _mean([r["latency_s"] for r in finished]),
        "verdict_via": Counter(r["verdict_via"] or "none" for r in finished),
        "tools_used": Counter(name for r in finished for name in r["tools_used"]),
        "review_approval": _rate(sum(approvals), len(approvals), repeats),
    }


# A run joins the saved comparison only once it has finished, so its trace no longer changes. The page rereads the
# comparison every few seconds while one runs, so each trace is read once.
_TRACES: dict[str, list[dict]] = {}


def _trace_events(run: dict) -> list[dict]:
    run_id = run.get("run_id")
    if not run_id:
        return []
    if run_id not in _TRACES:
        path = run.get("trace_path")
        path = Path(path) if path and Path(path).is_file() else find_trace(AgentConfig().trace_dir, run_id)
        try:
            events = load_trace(str(path)) if path else []
        except (OSError, ValueError):
            events = []
        if not events:
            return []  # not cached, in case the file turns up later
        _TRACES[run_id] = events
    return _TRACES[run_id]


def _scorecard_run(run: dict, events: list[dict]) -> dict:
    """The saved run keeps only the risk, but the scorecard needs the whole verdict. The trace's final event has it."""
    final = next((e["data"] for e in reversed(events) if e.get("type") == "final"), None)
    verdict = final.get("verdict") if isinstance(final, dict) else None
    return {**run, "verdict": verdict if isinstance(verdict, dict) else {"risk": run["risk"]}}


def cell_scorecard(runs: list[dict], messages: list[dict], model: str, system: str) -> dict | None:
    """The agent scorecard from agent/scorecard.py. Leaves out its dollar cost: the models run on our own cluster."""
    if not runs:
        return None
    traces = {r["run_id"]: _trace_events(r) for r in runs if r.get("run_id")}
    card = calculate_scorecard(runs=[_scorecard_run(r, traces.get(r.get("run_id"), [])) for r in runs],
                               messages=messages, system_name=system, model_name=model, traces=traces).to_dict()
    card["cost_and_latency"].pop("estimated_cost_usd", None)
    return card


def _cell(runs: list[dict], messages: list[dict], repeats: int, model: str, system: str) -> dict:
    labels = {m["id"]: m.get("label") for m in messages}
    done_repeats = max(1, len({r["repeat"] for r in runs}))
    return {"model": model, "system": system, **cell_metrics(runs, labels, min(repeats, done_repeats)),
            "scorecard": cell_scorecard(runs, messages, model, system)}


def _examples(messages: list[dict], runs: list[tuple[str, dict]]) -> list[dict]:
    """Each message with its runs. `runs` pairs each run with the key of the cell it is charted in."""
    examples = []
    for message in messages:
        mine = [(cell, r) for cell, r in runs if r["message_id"] == message["id"]]
        answers = {r["risk"] for _, r in mine if not r["error"]}
        examples.append({
            **message, "disagree": len(answers) > 1, "has_error": any(r["error"] for _, r in mine),
            "runs": [{"cell": cell, **{k: r[k] for k in ("model", "system", "repeat", "risk", "error", "run_id",
                                                         "verdict_via")}} for cell, r in mine]})
    return examples


def _warnings(warnings: list[str]) -> list[str]:
    # Older comparisons saved a live-mode warning; the "tools: live" badge already says so.
    return [w for w in warnings if "live lookups can change between runs" not in w]


def with_metrics(doc: dict) -> dict:
    """A saved comparison plus everything worked out from its runs, so a partial or cancelled one still reads well."""
    repeats = doc["config"]["repeats"]
    cells, cell_runs = {}, []
    for model in doc["config"]["models"]:
        for system in doc["config"]["systems"]:
            key = f"{model} · {system}"
            runs = [r for r in doc["runs"] if r["model"] == model and r["system"] == system]
            cells[key] = _cell(runs, doc["messages"], repeats, model, system)
            cell_runs += [(key, r) for r in runs]
    return {**doc, "warnings": _warnings(doc.get("warnings", [])), "cells": cells,
            "examples": _examples(doc["messages"], cell_runs)}


def _same_messages(a: list[dict], b: list[dict]) -> bool:
    fields = lambda ms: [(m["id"], m["text"], m.get("label")) for m in ms]  # noqa: E731
    return fields(a) == fields(b)


def merge_comparisons(docs: list[dict]) -> dict:
    """Saved comparisons on the same test set, shown as one: each model and system of each comparison is a cell.
    A model and system that appear in more than one comparison get the run time added to their name."""
    first = docs[0]
    if any(not _same_messages(d["messages"], first["messages"]) for d in docs[1:]):
        raise ValueError("These comparisons used different test sets, so their scores can't be compared.")
    count = sum(len(d["config"]["models"]) * len(d["config"]["systems"]) for d in docs)
    if count > MAX_CELLS:
        raise ValueError(f"These comparisons have {count} model and system combinations. Choose at most "
                         f"{MAX_CELLS}, so each can have its own color in the charts.")
    repeats = max(d["config"]["repeats"] for d in docs)
    modes = list(dict.fromkeys(d["config"]["tool_mode"] for d in docs))
    warnings = list(dict.fromkeys(w for d in docs for w in _warnings(d.get("warnings", []))))
    if len(modes) > 1:
        warnings.append(f"Tool mode differs between these comparisons ({', '.join(modes)}), so their lookups may "
                        "not have returned the same answers.")
    cells, cell_runs = {}, []
    for doc in docs:
        for model in doc["config"]["models"]:
            for system in doc["config"]["systems"]:
                key = f"{model} · {system}"
                if key in cells:
                    key = f"{key} · {doc.get('name') or doc['created'][5:16]}"
                runs = [r for r in doc["runs"] if r["model"] == model and r["system"] == system]
                cells[key] = _cell(runs, first["messages"], doc["config"]["repeats"], model, system)
                cell_runs += [(key, r) for r in runs]
    return {
        "id": "merged-" + "-".join(d["id"] for d in docs), "status": "combined", "error": None,
        "created": max(d["created"] for d in docs), "sources": len(docs), "test_set": first["test_set"],
        "config": {"models": list(dict.fromkeys(m for d in docs for m in d["config"]["models"])),
                   "systems": list(dict.fromkeys(s for d in docs for s in d["config"]["systems"])),
                   "repeats": repeats, "disabled_tools": first["config"].get("disabled_tools", []),
                   "tool_mode": modes[0] if len(modes) == 1 else "mixed"},
        "warnings": warnings, "messages": first["messages"], "cells": cells,
        "examples": _examples(first["messages"], cell_runs),
    }


def test_set_warnings(messages: list[dict], mode: str) -> list[str]:
    warnings = []
    labelled = [m for m in messages if m.get("label")]
    if not labelled:
        warnings.append("No message has a label, so the models' verdicts are shown side by side but not scored.")
    else:
        if len(labelled) < len(messages):
            missing = len(messages) - len(labelled)
            warnings.append(f"{missing} of {len(messages)} messages {'has' if missing == 1 else 'have'} no label. "
                            f"{'It is' if missing == 1 else 'They are'} compared across models but left out of the scores.")
        if len(labelled) < MIN_TEST_SET:
            warnings.append(f"Only {len(labelled)} labelled message{'s' if len(labelled) != 1 else ''}, so the error bars "
                            "will be wide. "
                            f"Use {MIN_TEST_SET} or more before drawing conclusions.")
        if len({m["label"] for m in labelled}) < 2:
            warnings.append("Every labelled message has the same label, so precision and recall won't mean much.")
    if mode == "mock":
        warnings.append("Tools are the mock server, so results only test the agent loop, not real checks.")
    elif mode == "replay":
        if not snapshot_exists():
            warnings.append("Replay mode is on, but mcp/data/lookup_snapshot.json is missing, so lookups have no data.")
    return warnings


def training_overlap_warnings(state: AppState, messages: list[dict], models: list[dict]) -> list[str]:
    """A fine-tuned model has seen its training data, so testing on that data flatters it."""
    fine_tuned = [m["id"] for m in models if m["parent"]]
    if not fine_tuned:
        return []
    if state.cluster is None:
        return [f"Not connected to the cluster, so {', '.join(fine_tuned)} could not be checked for overlap with "
                "the training data."]
    warnings, texts = [], [m["text"] for m in messages]
    for name in fine_tuned:
        try:
            lines = state.cluster.run_dataset(name).decode(errors="replace").splitlines()
            examples = [json.loads(line) for line in lines if line.strip()]
        except Exception as e:
            warnings.append(f"Could not check {name} for overlap with its training data: {e}")
            continue
        if overlap := count_overlap(texts, examples):
            warnings.append(f"{overlap} of {len(texts)} test messages are in {name}'s training data, so its score "
                            "will look better than it really is.")
    return warnings


def _save(doc: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    temporary = RESULTS_DIR / f".{doc['id']}.tmp"
    temporary.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
    temporary.replace(RESULTS_DIR / f"{doc['id']}.json")


def new_comparison_id() -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


def run_comparison(job: Job, state: AppState, doc: dict, disabled_tools: list[str]) -> dict:
    """Runs every model, system and repeat that doc["runs"] doesn't have yet, so a cut-off comparison can continue.
    Saved after each message, so a crash or cancel keeps what finished."""
    config = doc["config"]
    total = total_runs(doc)
    finished = {_run_key(r) for r in doc["runs"]}
    done = len(finished)
    _save(doc)
    try:
        cell = 0
        for model in config["models"]:
            for system in config["systems"]:
                cell += 1
                cfg = state.config(system, model=model, disabled_tools=disabled_tools,
                                   trace_group=f"compare/{doc['id']}")
                for repeat in range(1, config["repeats"] + 1):
                    def on_result(_i, message, result, model=model, system=system, repeat=repeat):
                        nonlocal done
                        done += 1
                        doc["runs"].append({
                            "message_id": message["id"], "model": model, "system": system, "repeat": repeat,
                            "risk": result.verdict.risk, "error": result.error, "run_id": result.run_id,
                            "findings": len(result.verdict.findings), **result.model_dump(include={
                                "tool_calls", "tools_used", "llm_calls", "prompt_tokens", "completion_tokens",
                                "latency_s", "review_rounds", "review_approved", "injection_detected", "verdict_via",
                                "trace_path"})})
                        _save(doc)
                        job.emit("progress", {"done": done, "total": total, "model": model, "system": system,
                                              "repeat": repeat, "message_id": message["id"], "risk": result.verdict.risk,
                                              "error": result.error})
                        if job.cancel.is_set():
                            raise JobCancelled

                    tag = f"{doc['id']}-c{cell}-r{repeat}"
                    pending = [m for m in doc["messages"] if (m["id"], model, system, repeat) not in finished]
                    if not pending:
                        continue
                    _forget_traces(cfg, pending, tag)
                    run_batch(pending, cfg, tag=tag, on_result=on_result)
    except JobCancelled:
        doc["status"] = "cancelled"
        _save(doc)
        raise
    except Exception as e:
        doc["status"], doc["error"] = "failed", str(e) or repr(e)
        _save(doc)
        raise
    doc["status"] = "done"
    _save(doc)
    return {"id": doc["id"]}


def _run_key(run: dict) -> tuple:
    return run["message_id"], run["model"], run["system"], run["repeat"]


def total_runs(doc: dict) -> int:
    config = doc["config"]
    return len(doc["messages"]) * len(config["models"]) * len(config["systems"]) * config["repeats"]


def _forget_traces(cfg: AgentConfig, messages: list[dict], tag: str) -> None:
    """A message cut off mid-run left a partial trace. Traces are appended to, so the rerun would add to it."""
    for m in messages:
        (Path(cfg.trace_dir) / cfg.trace_group / f"{m['id']}-{tag}.jsonl").unlink(missing_ok=True)


def agent_settings(cfg: AgentConfig) -> dict:
    return cfg.model_dump(include=set(AGENT_SETTINGS))


def continue_problems(doc: dict, settings: dict, mode: str) -> list[str]:
    """Why the rest of a comparison would not run the way its first part did. Empty if it would."""
    saved = doc["config"].get("agent_settings")
    if saved is None:
        return ["it was saved before ScamLens recorded the agent settings, so they can't be checked"]
    problems = [f"{key} was {saved.get(key)} and is now {settings[key]}"
                for key in AGENT_SETTINGS if saved.get(key) != settings[key]]
    if doc["config"]["tool_mode"] != mode:
        problems.append(f"the tool mode was {doc['config']['tool_mode']} and is now {mode}")
    return problems


def new_document(comparison_id: str, test_set: dict, models: list[str], systems: list[str], repeats: int,
                 disabled_tools: list[str], mode: str, warnings: list[str], name: str | None = None,
                 settings: dict | None = None) -> dict:
    return {
        "id": comparison_id, "name": (name or "").strip() or None, "status": "running",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "error": None,
        "test_set": {"name": test_set["name"], "messages": len(test_set["messages"])},
        "config": {"models": models, "systems": systems, "repeats": repeats, "disabled_tools": disabled_tools,
                   "tool_mode": mode, "agent_settings": settings},
        "warnings": warnings, "messages": test_set["messages"], "runs": [],
    }


def load_comparison(comparison_id: str) -> dict | None:
    path = RESULTS_DIR / f"{Path(comparison_id).name}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def list_comparisons() -> list[dict]:
    out = []
    for path in sorted(RESULTS_DIR.glob("*.json"), reverse=True) if RESULTS_DIR.is_dir() else []:
        try:
            doc = json.loads(path.read_text())
        except ValueError:
            continue
        out.append(_row(doc))
    return out


def _row(doc: dict) -> dict:
    """What the saved-comparisons table shows. Files saved before names existed have none."""
    return {"id": doc["id"], "name": doc.get("name"), "status": doc["status"], "created": doc["created"],
            "test_set": doc["test_set"], "config": doc["config"], "runs": len(doc["runs"]), "total": total_runs(doc)}


def rename_comparison(comparison_id: str, name: str) -> dict | None:
    """Set or clear (empty name) a saved comparison's name. None if it isn't saved."""
    doc = load_comparison(comparison_id)
    if doc is None:
        return None
    doc["name"] = name.strip() or None
    _save(doc)
    return _row(doc)
