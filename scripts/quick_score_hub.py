"""Keep a record of every quick_score training run in the repo, and put the trained models on the Hugging Face Hub.

The models are too big for GitHub (418 MB each), so mcp/data/quick_score/candidates/ is in .gitignore. This script
copies each run's small record files into docs/quick_score_runs/ (committed), and uploads the models themselves to
one Hub repo per run.

    python scripts/quick_score_hub.py export             # copy records into docs/quick_score_runs/ and write its README
    python scripts/quick_score_hub.py push --dry-run     # list what would be uploaded
    python scripts/quick_score_hub.py push               # upload every run that has a model on this laptop
    python scripts/quick_score_hub.py push google-bert-v8 distilbert-v2
    python scripts/quick_score_hub.py pull               # download the live model and make it live on this laptop
    python scripts/quick_score_hub.py pull distilbert-v2 --no-activate   # only add a run to the web app's list
    python scripts/quick_score_hub.py pull --all         # download every uploaded run, and make the live model live

Run `export` BEFORE downloading a model from the cluster in the web app (Fine-tune page, quick_score tab): the download replaces the run's folder and
drops eval_compare.json and most of meta.json. `export` never overwrites a record it already has (use --refresh to).

`push` needs a Hugging Face token with Write access: run `hf auth login` first.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "mcp" / "data" / "quick_score"
CANDIDATES = STORE / "candidates"
RECORDS = ROOT / "docs" / "quick_score_runs"

RECORD_FILES = ("params.json", "metrics.json", "meta.json", "eval_compare.json", "eval.json")
# Never uploaded: eval.json holds the full text of the test messages, log.txt and the rest are laptop notes.
NOT_UPLOADED = {"eval.json", "eval_compare.json", "log.txt", "metrics.json", "meta.json", "README.md", ".DS_Store"}
WEAK_VAL_F1 = 0.90  # runs below this are labelled as not having trained well
DEFAULT_ACCOUNT = "danjai"
COLLECTION_TITLE = "ScamLens quick_score models"
# Why a run was made the live model. Shown under the live model's name in docs/quick_score_runs/README.md.
CHOSEN = {
    "google-bert-v8": "It was chosen on its test scores: the highest test accuracy (tied with google-bert-v6) and the "
                      "highest scam recall of all the runs. Because the test set was used to choose it, its test "
                      "scores are likely to be a little higher than it would get on new messages.",
}


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def public_copy(file: str, data: dict) -> dict:
    """What is safe to publish. best_checkpoint is a path inside a teammate's cluster home directory."""
    if file == "metrics.json":
        return {k: v for k, v in data.items() if k != "best_checkpoint"}
    return data


def run_names() -> list[str]:
    names = set()
    for base in (CANDIDATES, RECORDS):
        if base.is_dir():
            names |= {f.name for f in base.iterdir() if f.is_dir() and (f / "params.json").exists()}

    def order(name: str):  # google-bert-v2 before google-bert-v10
        head, _, number = name.rpartition("-v")
        return (head, int(number)) if head and number.isdigit() else (name, 0)

    return sorted(names, key=order)


def record(name: str, file: str) -> dict | None:
    """A run's record file: the saved copy in docs/ first (a cluster download can't damage it), else the laptop's."""
    saved = read_json(RECORDS / name / file)
    if saved is not None:
        return saved
    data = read_json(CANDIDATES / name / file)
    return public_copy(file, data) if data is not None else None


def model_files(name: str) -> list[Path]:
    """The files that make up a run's model on this laptop, or [] when it is still only on the cluster."""
    folder = CANDIDATES / name
    if not ((folder / "config.json").exists() and (folder / "model.safetensors").exists()) \
            and not (folder / "linear_model.json").exists():
        return []
    return sorted(f for f in folder.iterdir() if f.is_file() and f.name not in NOT_UPLOADED)


def live_names() -> tuple[str | None, str | None]:
    """The live model and the one before it: this laptop's own note, else the copy `export` saved in docs/."""
    live = (read_json(STORE / "live.json") or {}).get("name")
    previous = (read_json(STORE / "previous" / "live.json") or {}).get("name")
    if live:
        return live, previous
    saved = read_json(RECORDS / "live.json") or {}
    return saved.get("name"), saved.get("previous")


def summary(name: str) -> dict:
    """One row of facts about a run, from its record files."""
    params, metrics, meta = (record(name, f) or {} for f in ("params.json", "metrics.json", "meta.json"))
    test = (record(name, "eval_compare.json") or {}).get("candidate") or {}
    kind = params.get("kind") or meta.get("kind") or "bert"
    val_f1 = metrics.get("val_f1_after")
    if val_f1 is None:
        val_f1 = (metrics.get("validation") or {}).get("f1")
    return {"name": name, "kind": kind, "params": params, "metrics": metrics, "meta": meta, "test": test,
            "base": params.get("base_model") or ("TF-IDF + logistic regression" if kind == "tfidf" else "?"),
            "rows": metrics.get("examples") or meta.get("rows"), "val_f1": val_f1,
            "weak": val_f1 is not None and val_f1 < WEAK_VAL_F1, "hub": read_json(RECORDS / name / "hub.json")}


def fmt(value, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def interval(metric: dict | None) -> str:
    if not metric:
        return "-"
    return f"{metric['value']:.3f} ({metric['low']:.3f} to {metric['high']:.3f})"


# ---------------------------------------------------------------------------
# export: records and the summary table in docs/quick_score_runs/
# ---------------------------------------------------------------------------
def export(refresh: bool) -> None:
    copied = 0
    for name in run_names():
        for file in RECORD_FILES:
            target = RECORDS / name / file
            data = read_json(CANDIDATES / name / file)
            if data is None or (target.exists() and not refresh):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(public_copy(file, data), indent=2) + "\n")
            copied += 1
    if (read_json(STORE / "live.json") or {}).get("name"):
        live, previous = live_names()
        RECORDS.mkdir(parents=True, exist_ok=True)
        (RECORDS / "live.json").write_text(json.dumps({"name": live, "previous": previous}, indent=2) + "\n")
    write_index()
    print(f"Copied {copied} record files. {len(run_names())} runs are listed in {RECORDS.relative_to(ROOT)}/README.md")


def write_index() -> None:
    live, previous = live_names()
    rows = [summary(n) for n in run_names()]
    lines = [
        "# quick_score training runs",
        "",
        "Every model trained for the `quick_score` tool, with its settings and scores. This file is written by",
        "`python scripts/quick_score_hub.py export`. Don't edit it by hand.",
        "",
        f"**Live model: `{live}`**" + (f" (before it: `{previous}`)" if previous else "") if live else
        "**Live model:** not recorded on the laptop that wrote this file",
        "",
        *([CHOSEN[live], ""] if live in CHOSEN else []),
        "| Run | Base model | Training rows | Epochs | LR | Max tokens | Val F1 | Test accuracy | Test recall "
        "| Test precision | Test F1 | False positives | Model |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        p, t = r["params"], r["test"]
        note = " **(live)**" if r["name"] == live else " (previous live)" if r["name"] == previous else ""
        note += " (did not train well)" if r["weak"] else ""
        fp = t.get("false_positives") or {}
        hub = f"[{r['hub']['repo']}](https://huggingface.co/{r['hub']['repo']})" if r["hub"] else "not uploaded"
        lines.append(
            f"| [{r['name']}]({r['name']}/){note} | {r['base']} | {r['rows'] or '-'} | {p.get('epochs', '-')} "
            f"| {p.get('lr', '-')} | {p.get('max_length', '-')} | {fmt(r['val_f1'])} "
            f"| {fmt((t.get('accuracy') or {}).get('value'))} | {fmt((t.get('recall') or {}).get('value'))} "
            f"| {fmt((t.get('precision') or {}).get('value'))} | {fmt(t.get('f1'))} "
            f"| {fp.get('count', '-')} of {fp.get('of', '-')} | {hub} |")
    lines += [
        "",
        "## Reading the table",
        "",
        "- **Test** columns are scored on the 178 hand-written messages in `mcp/data/training/sg_quick_score_test.csv`,",
        "  which are never in the training data. A message counts as a scam at a probability of 0.50 or more.",
        "- **Val F1** is measured on a slice of each run's own training data, so it can't be compared between runs that",
        "  trained on different data. The **Training rows** column shows which runs share a dataset.",
        "- **False positives** are genuine test messages the model called a scam.",
        "",
        "## Files for each run",
        "",
        "- `params.json`: the settings the run was trained with, and the SHA-256 of its training and test files",
        "- `metrics.json`: training summary (loss, validation F1, how the data was split)",
        "- `eval_compare.json`: test-set scores with 95% confidence intervals and the confusion matrix",
        "- `eval.json`: the probability given to each test message (only for runs scored on the laptop)",
        "- `meta.json`: which data files were used, and the cluster job number",
        "- `hub.json`: where the model was uploaded",
        "",
        "## Getting a model",
        "",
        "The models are on the Hugging Face Hub (the **Model** column). To download one and make it the live model:",
        "",
        "```",
        ".venv/bin/python scripts/quick_score_hub.py pull <run name>",
        "```",
        "",
        "It then appears in the web app (**Fine-tune** page, **quick_score** tab). Add `--no-activate` to download",
        "it without changing the live model, or use `pull --all` to download every run (about 6 GB).",
        "See the main [README](../../README.md#getting-the-quick_score-models).",
        "",
    ]
    RECORDS.mkdir(parents=True, exist_ok=True)
    (RECORDS / "README.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# push: one Hub repo per run
# ---------------------------------------------------------------------------
def repo_id(account: str, name: str) -> str:
    return f"{account}/scamlens-qs-{name}"


def model_card(r: dict, repo: str, live: str | None) -> str:
    p, m, t, meta = r["params"], r["metrics"], r["test"], r["meta"]
    bert = r["kind"] != "tfidf"
    front = ["---", "language: en", "pipeline_tag: text-classification", "tags:", "- scam-detection", "- sms",
             "- singapore"]
    if bert:
        front[2:2] = ["library_name: transformers", f"base_model: {p.get('base_model')}"]
    front.append("---")

    status = []
    if r["name"] == live:
        status.append("**This is the model ScamLens runs with.**")
    if r["weak"]:
        status.append(f"**This run did not train well** (validation F1 {fmt(r['val_f1'])}). It is published as a record "
                      "of what was tried, not for use.")
    if not status:
        status.append("This is one of the candidate models that was trained and compared. It is not the one ScamLens "
                      "runs with.")

    settings = [(k, p[k]) for k in ("base_model", "epochs", "lr", "batch_size", "max_length", "warmup_ratio",
                                    "weight_decay", "scheduler", "class_weights", "val_ratio", "seed",
                                    "max_word_features", "max_char_features", "l2_c", "steps", "prior_blend",
                                    "sg_weight") if k in p]
    data = [f"- Training examples: {r['rows'] or 'not recorded'}"
            + (f" ({m['train_examples']} to train, {m['val_examples']} to validate)" if m.get("train_examples") else "")]
    if meta.get("files"):
        data.append(f"- Files: {', '.join(meta['files'])}")
    if m.get("split") == "template_group":
        data.append(f"- Validation split by message template ({m.get('template_groups')} templates), so near-copies "
                    "of a training message are never in validation")
    if p.get("dataset_sha256"):
        data.append(f"- Training data SHA-256: `{p['dataset_sha256']}`")
    if p.get("test_sha256"):
        data.append(f"- Test data SHA-256: `{p['test_sha256']}`")

    results = []
    if r["val_f1"] is not None:
        results.append(f"- Validation F1: {fmt(r['val_f1'])}")
    if t:
        confusion, fp = t.get("confusion") or {}, t.get("false_positives") or {}
        results += [
            f"- Test set: {t.get('n')} hand-written Singapore messages that are never in the training data. "
            "A message counts as a scam at a probability of 0.50 or more. Ranges are 95% confidence intervals.",
            f"  - Accuracy: {interval(t.get('accuracy'))}",
            f"  - Scam recall: {interval(t.get('recall'))}",
            f"  - Scam precision: {interval(t.get('precision'))}",
            f"  - F1: {fmt(t.get('f1'))}",
            f"  - Genuine messages called a scam: {fp.get('count')} of {fp.get('of')}",
            f"  - Scams missed: {(confusion.get('scam') or {}).get('likely_genuine')} of "
            f"{sum((confusion.get('scam') or {}).values())}",
        ]

    if bert:
        usage = [
            "```python",
            "import torch",
            "from transformers import AutoModelForSequenceClassification, AutoTokenizer",
            "",
            f'repo = "{repo}"',
            "tokenizer = AutoTokenizer.from_pretrained(repo)",
            "model = AutoModelForSequenceClassification.from_pretrained(repo).eval()",
            "",
            'text = "DBS: Your account is suspended. Verify at dbs-sg-unlock.com"',
            "inputs = tokenizer(text, return_tensors=\"pt\", truncation=True)",
            "with torch.no_grad():",
            "    scam_prob = torch.softmax(model(**inputs).logits, dim=-1)[0, 1].item()",
            "print(scam_prob)",
            "```",
            "",
            "Labels: `0 = genuine`, `1 = scam`.",
            "",
            "### In ScamLens",
            "",
            "Add this line to `.env`. The model downloads the first time `quick_score` runs.",
            "",
            "```",
            f"SCAMLENS_QUICK_SCORE_MODEL={repo}",
            "```",
        ]
    else:
        usage = [
            "This is not a `transformers` model. `linear_model.json` holds a TF-IDF vocabulary and logistic regression",
            "weights that ScamLens scores in plain Python and NumPy.",
            "",
            "```",
            f"hf download {repo} linear_model.json --local-dir quick_score_tfidf",
            "```",
            "",
            "Then add this line to ScamLens's `.env`:",
            "",
            "```",
            "SCAMLENS_QUICK_SCORE_MODEL=quick_score_tfidf/linear_model.json",
            "```",
        ]

    lines = front + [
        "",
        f"# ScamLens quick_score: {r['name']}",
        "",
        "A classifier that reads the wording of an SMS or chat message and gives the probability that it is a scam.",
        "It is the `quick_score` tool of ScamLens, a scam-investigation agent built for a university course project "
        "(IS469).",
        "",
        *status,
        "",
        "## Training",
        "",
        "| Setting | Value |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in settings],
        "",
        "## Data",
        "",
        *data,
        "",
        "The training data is Singapore-style scam and genuine messages: messages taken from or rebuilt from public",
        "scam advisories, synthetic messages, generated bank alerts in genuine and scam pairs, and everyday SMS from",
        "public corpora.",
        "",
        "## Results",
        "",
        *(results or ["No scores were recorded for this run."]),
        "",
        "## How to use",
        "",
        *usage,
        "",
        "ScamLens reads the probability as: **high** from 0.70, **medium** from 0.50, **low** below that.",
        "",
        "## Limitations",
        "",
        "- It judges wording only. It does not check links, phone numbers or senders. In ScamLens those checks are",
        "  separate tools, and this score is only a first opinion.",
        "- It was trained on English messages in a Singapore setting (local banks, agencies and payment services).",
        "  Expect it to be less reliable elsewhere.",
        "- The test set is small (178 messages), so the confidence intervals are wide.",
        "- Don't use it alone to block or accuse anyone.",
        "",
    ]
    return "\n".join(lines)


def push(names: list[str], account: str, private: bool, dry_run: bool) -> None:
    unknown = [n for n in names if n not in run_names()]
    if unknown:
        sys.exit(f"No such run: {', '.join(unknown)}")
    chosen = names or run_names()
    ready = [n for n in chosen if model_files(n)]
    missing = [n for n in chosen if not model_files(n)]
    live, _ = live_names()

    for name in ready:
        files = model_files(name)
        size = sum(f.stat().st_size for f in files) / 1e6
        print(f"{repo_id(account, name)}  ({size:.0f} MB)")
        for f in files:
            print(f"    {f.name}")
        print("    README.md, metrics.json, meta.json (written by this script)")
    if missing:
        print(f"\nNo model on this laptop, so not uploaded: {', '.join(missing)}")
        print("Download them in the web app first (Fine-tune page, quick_score tab), after running `export`.")
    if dry_run:
        print(f"\nDry run: nothing was uploaded. {len(ready)} models would go to "
              f"{'private' if private else 'PUBLIC'} repos under {account}.")
        return
    if not ready:
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    try:
        me = api.whoami()
    except Exception:
        sys.exit("Not logged in to Hugging Face. Run `hf auth login` with a Write token first.")
    allowed = {me.get("name")} | {o.get("name") for o in me.get("orgs") or []}
    if account not in allowed:
        sys.exit(f"You are logged in as {me.get('name')!r}, which can't upload to {account!r}. "
                 f"Pass --account with one of: {', '.join(sorted(a for a in allowed if a))}")

    collection = api.create_collection(COLLECTION_TITLE, namespace=account, private=private, exists_ok=True,
                                       description="Every model trained for the ScamLens quick_score tool.")
    for name in ready:
        repo = repo_id(account, name)
        r = summary(name)
        api.create_repo(repo, private=private, exist_ok=True)
        operations = [CommitOperationAdd(f.name, str(f)) for f in model_files(name)]
        extras = {"README.md": model_card(r, repo, live),
                  "metrics.json": json.dumps(r["metrics"], indent=2) + "\n",
                  # meta.json makes the folder show up as a downloaded run in a teammate's web app.
                  "meta.json": json.dumps({"kind": r["kind"], "status": "ready"}, indent=2) + "\n"}
        operations += [CommitOperationAdd(path, text.encode()) for path, text in extras.items()]
        print(f"Uploading {repo} ...", flush=True)
        api.create_commit(repo, operations, commit_message=f"Upload {name}")
        api.add_collection_item(collection.slug, repo, item_type="model", exists_ok=True)
        (RECORDS / name).mkdir(parents=True, exist_ok=True)
        (RECORDS / name / "hub.json").write_text(json.dumps(
            {"repo": repo, "uploaded": time.strftime("%Y-%m-%d")}, indent=2) + "\n")
    write_index()
    print(f"\nUploaded {len(ready)} models. Collection: https://huggingface.co/collections/{collection.slug}")
    print(f"{RECORDS.relative_to(ROOT)}/README.md now links to them. Commit that folder.")


# ---------------------------------------------------------------------------
# pull: get a model from the Hub onto this laptop
# ---------------------------------------------------------------------------
def download(store, name: str) -> None:
    """Download a run into candidates/<name>/, where the web app lists it. Skips a run already on this laptop."""
    hub = read_json(RECORDS / name / "hub.json")
    if not hub:
        sys.exit(f"{name!r} has not been uploaded (no {RECORDS.relative_to(ROOT)}/{name}/hub.json).")
    if store.meta(name) and store.has_model(name) and model_files(name):
        print(f"{name} is already on this laptop.")
        return
    from huggingface_hub import snapshot_download

    print(f"Downloading {hub['repo']} ...", flush=True)
    snapshot_download(hub["repo"], local_dir=str(CANDIDATES / name))


def pull(name: str | None, activate: bool, everything: bool = False) -> None:
    """Download a run (or with everything=True, every uploaded run) and make it, or the team's live run, the live
    model. Going through the web app's own activate() means the app shows the run's name, and Undo works."""
    live_name = (read_json(RECORDS / "live.json") or {}).get("name")
    name = name or live_name
    if not name and not (everything and not activate):
        sys.exit("Which run? Give its name, for example: pull google-bert-v8")

    sys.path.insert(0, str(ROOT))
    from web.quick_score_runs import ModelStore

    store = ModelStore(STORE)
    if everything:
        names = [n for n in run_names() if (RECORDS / n / "hub.json").exists()]
        print(f"Downloading {len(names)} runs, about 6 GB in all.", flush=True)
        for n in names:
            download(store, n)
        print(f"All {len(names)} runs are in the web app's list (Fine-tune page, quick_score tab).")
    else:
        download(store, name)
    if not activate:
        if not everything:
            print(f"{name} is in the web app's list (Fine-tune page, quick_score tab). It is not the live model.")
        return

    live = store.live()
    if live["name"] == name:
        print(f"{name} is already the live model.")
    else:
        store.activate(name)
        print(f"{name} is now the live model. Restart the web app if it is running.")
    if override := os.getenv("SCAMLENS_QUICK_SCORE_MODEL", "").strip():
        print(f"Warning: SCAMLENS_QUICK_SCORE_MODEL={override} is set, so ScamLens uses that instead. "
              "Remove that line from .env to use the live model.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = ap.add_subparsers(dest="command", required=True)
    e = commands.add_parser("export", help="copy run records into docs/quick_score_runs/")
    e.add_argument("--refresh", action="store_true", help="overwrite records that are already saved")
    p = commands.add_parser("push", help="upload models to the Hugging Face Hub")
    p.add_argument("names", nargs="*", help="runs to upload (default: every run with a model on this laptop)")
    p.add_argument("--account", default=DEFAULT_ACCOUNT, help=f"Hub user or organisation (default {DEFAULT_ACCOUNT})")
    p.add_argument("--private", action="store_true", help="make the repos private (default: public)")
    p.add_argument("--dry-run", action="store_true", help="only list what would be uploaded")
    g = commands.add_parser("pull", help="download a model from the Hub and make it live")
    g.add_argument("name", nargs="?", help="run to download (default: the live model)")
    g.add_argument("--all", action="store_true", help="download every uploaded run (the live model is still made live)")
    g.add_argument("--no-activate", action="store_true", help="only download; leave the live model as it is")
    args = ap.parse_args()
    if args.command == "export":
        export(args.refresh)
    elif args.command == "pull":
        if args.all and args.name:
            ap.error("pull: give a run name or --all, not both")
        pull(args.name, not args.no_activate, args.all)
    else:
        push(args.names, args.account, args.private, args.dry_run)


if __name__ == "__main__":
    main()
