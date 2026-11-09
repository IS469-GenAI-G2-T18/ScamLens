"""quick_score models on the laptop: trained candidates, the live model, and switching between them.

    mcp/data/quick_score/
    ├── hf_model/               live BERT model (wins over linear_model.json, see quick_score.py)
    ├── linear_model.json       live TF-IDF model
    ├── live.json               which candidate is live, written by activate()
    ├── previous/               what activate() replaced, for undo()
    └── candidates/<name>/      one trained model: meta.json, params.json, eval.json, log.txt and the model files

A candidate only goes live through activate(), so training never changes what the agent uses.
"""
from __future__ import annotations

import contextlib
import csv
import filecmp
import io
import json
import os
import re
import shutil
import time
from pathlib import Path

from agent.config import ROOT
from cluster.client import ClusterError, TfidfParams, _check_name
from cluster.dataset import ClassifierDataset

from .comparison import scam_metrics

STORE_DIR = ROOT / "mcp" / "data" / "quick_score"
THRESHOLD = 0.5
NOTES = {"meta.json", "params.json", "eval.json", "eval_compare.json", "log.txt", "metrics.json"}


def write_json(path: Path, data) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temporary.replace(path)


def _folder_created(folder: Path) -> float:
    """When a run's folder was made, for runs from before meta.json recorded it. The folder is made on submit and
    removed when a run is deleted or trained again, so this is the submit time. macOS and Windows keep a creation
    time; elsewhere the last change is the closest there is."""
    info = folder.stat()
    return getattr(info, "st_birthtime", None) or info.st_ctime


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _scoring():
    """quick_score's scorers. Imported late: the training script puts mcp/ on sys.path."""
    from scripts import train_quick_score  # noqa: F401  (adds mcp/ to sys.path)
    from scamlens_tools import quick_score as qs
    return qs


def metrics_for(rows: list[dict], probs: list[float]) -> dict:
    """The page's numbers for one model: accuracy, precision, recall, F1 and false alarms on genuine rows."""
    pairs = [(r["label"], "likely_scam" if p >= THRESHOLD else "likely_genuine") for r, p in zip(rows, probs)]
    out = scam_metrics(pairs)
    genuine = sum(1 for r in rows if r["label"] == "genuine")
    out["false_positives"] = {"count": out["confusion"]["genuine"].get("likely_scam", 0), "of": genuine}
    return out


class ModelStore:
    def __init__(self, base: Path):
        self.base = base
        self.candidates = base / "candidates"
        self.previous = base / "previous"
        self.hf_dir = base / "hf_model"
        self.linear = base / "linear_model.json"
        self.live_note = base / "live.json"
        # The original repo model, kept unchanged so every run is measured against the same reference.
        self.baseline = base / "baseline" / "linear_model.json"

    # ---- candidates ------------------------------------------------------------------

    def candidate(self, name: str) -> Path:
        try:
            return self.candidates / _check_name(name)
        except ClusterError as e:
            raise ValueError(str(e)) from e

    def meta(self, name: str) -> dict | None:
        return read_json(self.candidate(name) / "meta.json")

    def set_meta(self, name: str, **changes) -> dict:
        folder = self.candidate(name)
        folder.mkdir(parents=True, exist_ok=True)
        meta = (self.meta(name) or {}) | changes
        write_json(folder / "meta.json", meta)
        return meta

    def reset(self, name: str) -> None:
        """Remove a run's folder, so it can be trained again from the start. Never touches a live model."""
        shutil.rmtree(self.candidate(name), ignore_errors=True)

    def list(self) -> list[dict]:
        out = []
        if self.candidates.is_dir():
            for folder in sorted(self.candidates.iterdir()):
                if folder.is_dir() and (meta := read_json(folder / "meta.json")):
                    out.append({"name": folder.name, **meta, "created": meta.get("created") or _folder_created(folder),
                                "has_model": self.has_model(folder.name), "params": read_json(folder / "params.json")})
        return out

    def cluster_copies(self) -> set[str]:
        """Runs whose cluster params.json and metrics.json are already in their laptop folder."""
        if not self.candidates.is_dir():
            return set()
        return {f.name for f in self.candidates.iterdir()
                if (f / "params.json").is_file() and (f / "metrics.json").is_file()}

    def keep_cluster_copy(self, name: str, params: dict | None, metrics: dict | None) -> None:
        """Save a finished cluster run's settings and summary, so listing runs doesn't fetch them again. They can't
        change once the model exists: a finished run can't be resubmitted, and deleting it removes this folder."""
        if not params or metrics is None:
            return
        folder = self.candidate(name)
        folder.mkdir(parents=True, exist_ok=True)
        for file, data in (("params.json", params), ("metrics.json", metrics)):
            if not (folder / file).exists():
                write_json(folder / file, data)

    def has_model(self, name: str) -> bool:
        folder = self.candidate(name)
        return (folder / "linear_model.json").exists() or (folder / "config.json").exists()

    def log(self, name: str) -> str:
        try:
            return (self.candidate(name) / "log.txt").read_text()[-20000:]
        except OSError:
            return ""

    # ---- TF-IDF training (on the laptop) --------------------------------------------

    def train_tfidf(self, name: str, training: list[ClassifierDataset], test: ClassifierDataset | None,
                    params: TfidfParams) -> dict:
        """Train, then score the test file. Runs on a background thread; meta.json says how far it got."""
        from scripts.train_quick_score import load_multiple_datasets, train_linear

        folder = self.candidate(name)
        if folder.exists() and self.has_model(name):
            raise ValueError(f"A quick_score model named {name!r} already exists. Choose another name.")
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "params.json", {"kind": "tfidf", **params.__dict__})
        self.set_meta(name, kind="tfidf", status="training", created=time.time(), error=None,
                      files=[d.filename for d in training], test_file=test.filename if test else None)
        data = folder / "data"
        data.mkdir(exist_ok=True)
        paths = []
        for i, dataset in enumerate(training):
            # The file name is kept, because train_linear's sg_weight applies to files with "sg" in their name.
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(dataset.filename).stem)[:60] or "data"
            path = data / f"{i:02d}_{stem}.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["text", "label"])
                writer.writeheader()
                writer.writerows(dataset.rows)
            paths.append(path)

        log = io.StringIO()
        try:
            with contextlib.redirect_stdout(log):
                texts, labels, weights, is_sg = load_multiple_datasets(paths, sg_weight=params.sg_weight)
                validation = train_linear(
                    texts, labels, folder / "linear_model.json", val_ratio=params.val_ratio,
                    max_word_features=params.max_word_features, max_char_features=params.max_char_features,
                    sample_weights=weights, is_sg_mask=is_sg, seed=params.seed, l2_c=params.l2_c, lr=params.lr,
                    steps=params.steps, prior_blend=params.prior_blend)
        except Exception as e:
            (folder / "log.txt").write_text(log.getvalue() + f"\nTraining failed: {e!r}\n")
            self.set_meta(name, status="failed", error=str(e) or repr(e))
            raise
        (folder / "log.txt").write_text(log.getvalue())
        write_json(folder / "metrics.json", {"validation": validation, "examples": len(texts)})

        qs = _scoring()
        qs.reset_cache()
        if test:
            probs = [qs._score_with_linear_json(r["text"], str(folder / "linear_model.json"))["scam_prob"]
                     for r in test.rows]
            result = {"status": "ok", "source": "test", "total_rows": len(test.rows),
                      "rows": [{**r, "prob": p} for r, p in zip(test.rows, probs)]}
        else:
            result = {"status": "not_available",
                      "reason": "No test file was given. The saved model is refitted on every row, so there are "
                                "no held-out rows left to score it on."}
        write_json(folder / "eval.json", result)
        self.set_meta(name, status="ready", finished=time.time())
        return {"name": name, "validation": validation}

    # ---- the live model ----------------------------------------------------------------

    def live(self) -> dict:
        """What quick_score() would use right now, in its own order of precedence."""
        override = os.getenv("SCAMLENS_QUICK_SCORE_MODEL", "").strip() or None
        note = read_json(self.live_note) or {}
        if (self.hf_dir / "config.json").exists():
            kind = "bert"
        elif self.linear.exists():
            kind = "tfidf"
        else:
            kind = "builtin"
        name = note.get("name") if note.get("kind") == kind else None
        return {"kind": kind, "name": name, "activated_at": note.get("activated_at") if name else None,
                "override": override, "can_undo": self.previous.is_dir(),
                "label": name or {"bert": "BERT model in hf_model/", "tfidf": "linear_model.json (from the repo)",
                                  "builtin": "built-in default"}[kind]}

    def _live_key(self) -> str:
        """Changes whenever the live model's files change, so cached comparisons know they are stale."""
        live = self.live()
        target = self.hf_dir / "config.json" if live["kind"] == "bert" else self.linear
        stamp = target.stat().st_mtime if target.exists() else 0
        return f"{live['kind']}:{live['name']}:{stamp}:{live['override']}"

    def _stamp(self, *paths: Path) -> str:
        return ":".join(str(p.stat().st_mtime) if p.exists() else "-" for p in paths)

    def _score(self, kind: str, path: Path | None, texts: list[str], override: bool = False) -> tuple[list[float], str]:
        """Scores from one model: a BERT folder, a TF-IDF file or the built-in default. override uses quick_score()."""
        qs = _scoring()
        qs.reset_cache()
        if override:
            score = qs.quick_score
        elif kind == "bert":
            score = lambda t: qs._score_with_hf(t, str(path))  # noqa: E731
        elif kind == "tfidf":
            score = lambda t: qs._score_with_linear_json(t, str(path))  # noqa: E731
        else:
            score = qs._score_builtin
        results = [score(t) for t in texts]
        return [r.get("scam_prob", 0.0) for r in results], (results[0].get("model", "") if results else "")

    def live_probs(self, texts: list[str]) -> tuple[list[float], str]:
        """The live model's scores, resolved the same way as live(). An env override is honoured as quick_score() would."""
        live = self.live()
        path = self.hf_dir if live["kind"] == "bert" else self.linear if live["kind"] == "tfidf" else None
        return self._score(live["kind"], path, texts, override=bool(live["override"]))

    def _previous_model(self) -> dict | None:
        """The model the last activate() replaced, as kept in previous/ for undo()."""
        if not self.previous.is_dir():
            return None
        note = read_json(self.previous / "live.json") or {}
        if (self.previous / "hf_model" / "config.json").exists():
            kind, path = "bert", self.previous / "hf_model"
        elif (self.previous / "linear_model.json").exists():
            kind, path = "tfidf", self.previous / "linear_model.json"
        else:
            kind, path = "builtin", None
        name = note.get("name") if note.get("kind") == kind else None
        default = {"bert": "BERT model in hf_model/", "tfidf": "linear_model.json", "builtin": "built-in default"}[kind]
        return {"kind": kind, "path": path, "label": name or default}

    def _is_baseline(self, path: Path | None) -> bool:
        return bool(path) and path.is_file() and self.baseline.is_file() and filecmp.cmp(path, self.baseline, shallow=False)

    def compare(self, name: str, result: dict) -> dict:
        """The candidate's held-out answers (eval.json) next to other models' answers on the same rows.

        Rows: this run; the live model (or, once this run is live, the model it replaced); and the original repo
        model as a fixed baseline. A model that is the baseline is shown once, labelled as such.
        """
        if result.get("status") != "ok":
            return result
        folder = self.candidate(name)
        folder.mkdir(parents=True, exist_ok=True)
        key = ":".join([self._live_key(), self._stamp(self.previous / "linear_model.json",
                                                      self.previous / "hf_model" / "config.json", self.baseline)])
        cached = read_json(folder / "eval_compare.json")
        if cached and cached.get("live_key") == key and cached.get("rows") == len(result["rows"]) and "models" in cached:
            return cached
        rows = result["rows"]
        texts = [r["text"] for r in rows]
        candidate = metrics_for(rows, [r["prob"] for r in rows])
        models = [{"role": "candidate", "label": f"{name} (this run)", "model": None, "metrics": candidate}]
        live = self.live()
        out = {"status": "ok", "source": result.get("source"), "rows": len(rows), "live_key": key,
               "threshold": THRESHOLD, "candidate": candidate, "live": None, "live_model": None}
        baseline_shown = False

        if live["name"] == name and not live["override"]:
            previous = self._previous_model()
            if previous:
                probs, model = self._score(previous["kind"], previous["path"], texts)
                baseline_shown = self._is_baseline(previous["path"])
                label = "original repo model (baseline)" if baseline_shown else previous["label"]
                models.append({"role": "previous", "label": f"Previous model: {label}", "model": model,
                               "metrics": metrics_for(rows, probs)})
        else:
            probs, model = self.live_probs(texts)
            out["live"], out["live_model"] = metrics_for(rows, probs), model
            baseline_shown = live["kind"] == "tfidf" and not live["override"] and self._is_baseline(self.linear)
            label = "original repo model (baseline)" if baseline_shown else live["label"]
            models.append({"role": "live", "label": f"Live model: {label}", "model": model, "metrics": out["live"]})

        if self.baseline.is_file() and not baseline_shown:
            probs, model = self._score("tfidf", self.baseline, texts)
            models.append({"role": "baseline", "label": "Original repo model (baseline)", "model": model,
                           "metrics": metrics_for(rows, probs)})

        warnings = []
        if len(rows) < 30:
            warnings.append(f"Only {len(rows)} rows were scored, so the intervals are wide. Use 30 or more.")
        if result.get("source") == "validation":
            warnings.append("Scored on validation rows split from the training files, not a separate test file.")
        out |= {"models": models, "warnings": warnings}
        write_json(folder / "eval_compare.json", out)
        return out

    def activate(self, name: str) -> dict:
        """Make a candidate live. What it replaces goes to previous/, so undo() can bring it back."""
        meta = self.meta(name)
        if not meta or not self.has_model(name):
            raise ValueError(f"{name!r} has no trained model on this laptop yet. Download it first.")
        folder = self.candidate(name)
        shutil.rmtree(self.previous, ignore_errors=True)
        self.previous.mkdir(parents=True)
        if self.hf_dir.exists():
            self.hf_dir.rename(self.previous / "hf_model")
        if self.linear.exists():
            shutil.copy2(self.linear, self.previous / "linear_model.json")
        if self.live_note.exists():
            shutil.copy2(self.live_note, self.previous / "live.json")

        if meta["kind"] == "bert":
            temporary = self.base / "hf_model.tmp"
            shutil.rmtree(temporary, ignore_errors=True)
            temporary.mkdir()
            for f in folder.iterdir():
                if f.is_file() and f.name not in NOTES:
                    shutil.copy2(f, temporary / f.name)
            temporary.rename(self.hf_dir)
        else:
            # hf_model/ is already in previous/, so the linear model is what quick_score() picks up now.
            temporary = self.linear.with_suffix(".tmp")
            shutil.copy2(folder / "linear_model.json", temporary)
            temporary.replace(self.linear)
        write_json(self.live_note, {"name": name, "kind": meta["kind"], "activated_at": time.time()})
        _scoring().reset_cache()
        return self.live()

    def undo(self) -> dict:
        """Put back what the last activate() replaced."""
        if not self.previous.is_dir():
            raise ValueError("There is nothing to undo.")
        shutil.rmtree(self.hf_dir, ignore_errors=True)
        if (self.previous / "hf_model").exists():
            (self.previous / "hf_model").rename(self.hf_dir)
        if (self.previous / "linear_model.json").exists():
            shutil.copy2(self.previous / "linear_model.json", self.linear)
        else:  # there was none before, so the one activate() wrote goes too
            self.linear.unlink(missing_ok=True)
        if (self.previous / "live.json").exists():
            shutil.copy2(self.previous / "live.json", self.live_note)
        else:
            self.live_note.unlink(missing_ok=True)
        shutil.rmtree(self.previous, ignore_errors=True)
        _scoring().reset_cache()
        return self.live()


def store() -> ModelStore:
    """Read STORE_DIR at call time, so tests can point it at a temporary folder."""
    return ModelStore(STORE_DIR)
