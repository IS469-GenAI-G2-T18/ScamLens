"""Fine-tune a BERT-style classifier for quick_score. Runs on a GPU node through cluster/quick_score.sbatch.

Input: JSONL rows {"text": ..., "label": "scam" | "genuine"} (the web app writes these from uploaded files).
The finished model is a Hugging Face sequence-classification folder that mcp/scamlens_tools/quick_score.py loads.
It only appears in its final folder when training finished, so a half-trained model can't be downloaded.

Files for the web app:
    qs_runs/<name>/metrics.jsonl    one line per logged step (same format as the LLM runs, plus val_f1)
    qs_models/<name>/metrics.json   summary of the run
    qs_models/<name>/eval.json      scam probability for each held-out row, scored on the laptop
"""
import argparse
import json
import math
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path

try:  # on the cluster this file sits next to finetune.py; in the repo's tests it is a package module
    from finetune import cadence, metrics_row, total_steps, write_json
except ImportError:  # pragma: no cover - exercised by the tests' import path
    from cluster.finetune import cadence, metrics_row, total_steps, write_json

LABELS = {"genuine": 0, "scam": 1}
EVAL_MAX_ROWS = 5000
TEMPLATE_OVERLAP = 0.6   # word-set Jaccard at which two messages count as the same template

_LINK = re.compile(r"https?://\S+|\b[\w-]+(?:\.[\w-]+)*\.[a-z]{2,6}\b\S*")
_NUMBER = re.compile(r"\d[\d,.:]*")
_WORD = re.compile(r"[a-z]+|URL|N")


def load_rows(path: Path) -> list[dict]:
    """Rows with text and a known label. Anything else is skipped (the app checked the file already)."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row.get("text"), str) and row["text"].strip() and row.get("label") in LABELS:
            rows.append({"text": row["text"], "label": row["label"]})
    return rows


def template_words(text: str) -> frozenset[str]:
    """The words of a message with links and numbers blanked, so "SGD 41.51 ... dbs-verify.site" and
    "SGD 8.91 ... ocbc-cancel.top" look the same."""
    text = _LINK.sub(" URL ", text.lower())
    return frozenset(_WORD.findall(_NUMBER.sub(" N ", text)))


def template_groups(texts: list[str], overlap: float = TEMPLATE_OVERLAP) -> list[int]:
    """A group number for each text. A text joins the first group whose first text shares at least `overlap`
    of their combined words (Jaccard), so one template with the agency or amount swapped is one group.

    Uses a prefix filter: two word sets with Jaccard >= t must share one of their rarest |X| - ceil(t|X|) + 1 words,
    so each text is only compared with the groups indexed under those words. That keeps 10k rows to seconds."""
    sets = [template_words(t) for t in texts]
    frequency = Counter(w for words in sets for w in words)

    def prefix(words: frozenset[str]) -> list[str]:
        rare_first = sorted(words, key=lambda w: (frequency[w], w))
        return rare_first[:len(words) - math.ceil(overlap * len(words)) + 1]

    firsts: list[frozenset[str]] = []
    index: dict[str, list[int]] = {}
    groups = []
    for words in sets:
        found = None
        if words:
            for g in dict.fromkeys(g for w in prefix(words) for g in index.get(w, ())):
                shared = len(words & firsts[g])
                if shared / (len(words) + len(firsts[g]) - shared) >= overlap:
                    found = g
                    break
        if found is None:
            found = len(firsts)
            firsts.append(words)
            for w in prefix(words):
                index.setdefault(w, []).append(found)
        groups.append(found)
    return groups


def group_split(rows: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict], int]:
    """(train, validation, number of template groups). Like finetune.split, per class, but a template group is never
    split between train and validation, so validation can't be passed by remembering a near-copy.
    A group goes with the label of its first row; each class with two or more groups gets at least one in validation."""
    group_of = template_groups([r["text"] for r in rows])
    members: dict[int, list[dict]] = {}
    for row, g in zip(rows, group_of):
        members.setdefault(g, []).append(row)
    if len(rows) < 10 or val_ratio <= 0:
        return rows[:], [], len(members)
    rng = random.Random(seed)
    by_label: dict = {}
    for group in members.values():
        by_label.setdefault(group[0].get("label"), []).append(group)
    train, val = [], []
    for groups in by_label.values():
        rng.shuffle(groups)
        target = int(sum(len(g) for g in groups) * val_ratio)
        taken, chosen = 0, set()
        for i, group in enumerate(groups):
            if taken + len(group) <= target:
                chosen.add(i)
                taken += len(group)
        if not chosen and len(groups) >= 2 and len(by_label) > 1:
            chosen.add(min(range(len(groups)), key=lambda i: len(groups[i])))
        for i, group in enumerate(groups):
            (val if i in chosen else train).extend(group)
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val, len(members)


def class_weights(labels: list[str], mode: str) -> list[float] | None:
    """'balanced' gives each class the same total weight: n / (2 * count). 'none' leaves the loss unweighted."""
    if mode == "none":
        return None
    counts = [sum(1 for label in labels if LABELS[label] == k) for k in (0, 1)]
    if min(counts) == 0:
        return None
    return [len(labels) / (2 * c) for c in counts]


def qs_metrics_row(logs: dict, step: int, max_steps: int, now: float) -> dict | None:
    """The LLM runs' metrics row, plus the validation F1 for the scam class when this log is an evaluation."""
    row = metrics_row(logs, step, max_steps, now)
    if row is not None and "val_loss" in row and "eval_f1" in logs:
        row["val_f1"] = logs["eval_f1"]
    return row


def f1_for_scam(predicted: list[int], truth: list[int]) -> float:
    tp = sum(1 for p, t in zip(predicted, truth) if p == 1 and t == 1)
    fp = sum(1 for p, t in zip(predicted, truth) if p == 1 and t == 0)
    fn = sum(1 for p, t in zip(predicted, truth) if p == 0 and t == 1)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def eval_result(rows: list[dict], probs: list[float], source: str) -> dict:
    return {"status": "ok", "source": source, "total_rows": len(rows),
            "rows": [{"text": r["text"], "label": r["label"], "prob": round(float(p), 6)} for r, p in zip(rows, probs)]}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="params.json from the app. Command-line values override it.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--test-dataset", type=Path, help="Scored after training instead of the validation rows")
    parser.add_argument("--run-dir", type=Path, required=True, help="Checkpoints and metrics for this run")
    parser.add_argument("--model-dir", type=Path, required=True, help="Where the finished model goes")
    parser.add_argument("--base-model", default="google-bert/bert-base-uncased")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--scheduler", default="linear")
    parser.add_argument("--class-weights", default="balanced", choices=["balanced", "none"])
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Train on CPU (for smoke tests)")
    known, _ = parser.parse_known_args(argv)
    if known.config:
        config = json.loads(known.config.read_text())
        parser.set_defaults(**{a.dest: config[a.dest] for a in parser._actions if a.dest in config and not a.required})
    return parser.parse_args(argv)


def score(model, tokenizer, texts: list[str], max_length: int, batch_size: int) -> list[float]:
    """Scam probability for each text."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    probs = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start:start + batch_size], truncation=True, max_length=max_length, padding=True,
                        return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        probs += torch.softmax(logits.float(), dim=-1)[:, LABELS["scam"]].cpu().tolist()
    return probs


def main() -> None:
    args = parse_args()

    # Imported here so the helpers above can be tested without torch.
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    args.run_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.dataset)
    if len({r["label"] for r in rows}) < 2:
        raise SystemExit("The training data needs both scam and genuine rows.")
    train_rows, val_rows, n_groups = group_split(rows, args.val_ratio, args.seed)
    print(f"{len(rows)} rows in {n_groups} template groups: {len(train_rows)} to train, {len(val_rows)} to validate "
          "(whole groups, so near-copies stay on one side)", flush=True)

    # A job requeued during the final scoring already has its model, so it only needs to finish scoring.
    if (args.model_dir / "config.json").exists():
        print(f"Model already trained: {args.model_dir}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
        if not args.cpu:
            model.to("cuda")
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.base_model)
        model = train(args, tokenizer, train_rows, val_rows, len(rows), n_groups)

    eval_file = args.model_dir / "eval.json"
    if not eval_file.exists():
        try:
            if args.test_dataset:
                held_out, source = load_rows(args.test_dataset), "test"
            else:
                held_out, source = val_rows, "validation"
            held_out = held_out[:EVAL_MAX_ROWS]
            if not held_out:
                result = {"status": "not_available", "reason": "No test file and no validation rows to score."}
            else:
                probs = score(model, tokenizer, [r["text"] for r in held_out], args.max_length, args.batch_size * 2)
                result = eval_result(held_out, probs, source)
        except Exception as e:
            print(f"Scoring failed, but the model is saved: {e!r}", flush=True)
            result = {"status": "failed", "error": repr(e)}
        write_json(eval_file, result)
        print(f"Evaluation: {result['status']}", flush=True)


def train(args, tokenizer, train_rows, val_rows, n_rows, n_groups):
    """Train and save the model. Returns it, still on the GPU."""
    import torch
    from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainerCallback,
                              TrainingArguments)
    from transformers.trainer_utils import get_last_checkpoint

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, num_labels=2, id2label={v: k for k, v in LABELS.items()}, label2id=LABELS)

    def encode(subset):
        enc = tokenizer([r["text"] for r in subset], truncation=True, max_length=args.max_length)
        return [{"input_ids": ids, "attention_mask": mask, "labels": LABELS[r["label"]]}
                for ids, mask, r in zip(enc["input_ids"], enc["attention_mask"], subset)]

    train_data, val_data = encode(train_rows), encode(val_rows)
    weights = class_weights([r["label"] for r in train_rows], args.class_weights)
    print(f"Class weights (genuine, scam): {weights}", flush=True)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            weight = torch.tensor(weights, device=outputs.logits.device, dtype=outputs.logits.dtype) if weights else None
            loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight)
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(prediction):
        predicted = prediction.predictions.argmax(-1).tolist()
        return {"f1": f1_for_scam(predicted, prediction.label_ids.tolist())}

    metrics_file = args.run_dir / "metrics.jsonl"

    class MetricsLogger(TrainerCallback):
        def on_log(self, _args, state, control, logs=None, **kwargs):
            if row := qs_metrics_row(logs or {}, state.global_step, state.max_steps, time.time()):
                with metrics_file.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                    f.flush()

    steps = total_steps(len(train_data), args.batch_size, 1, args.epochs)
    logging_steps, eval_steps = cadence(steps)
    checkpoints = args.run_dir / "checkpoints"
    on_gpu = not args.cpu and torch.cuda.is_available()
    training = TrainingArguments(
        output_dir=str(checkpoints),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        warmup_steps=int(steps * args.warmup_ratio),
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.scheduler,
        logging_steps=logging_steps,
        logging_first_step=True,
        eval_strategy="steps" if val_data else "no",
        eval_steps=eval_steps,
        # Two checkpoints: the best one (kept for load_best_model_at_end) and the latest (to resume a requeued job).
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=bool(val_data),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=on_gpu,
        use_cpu=not on_gpu,
        seed=args.seed,
        report_to=[],
        remove_unused_columns=False,
    )
    trainer = WeightedTrainer(model=model, args=training, train_dataset=train_data, eval_dataset=val_data or None,
                              data_collator=DataCollatorWithPadding(tokenizer),
                              compute_metrics=compute_metrics if val_data else None, callbacks=[MetricsLogger()])

    resume_from = get_last_checkpoint(str(checkpoints)) if checkpoints.is_dir() else None
    print(f"Resuming from {resume_from}" if resume_from else "Starting training", flush=True)
    result = trainer.train(resume_from_checkpoint=resume_from)

    metrics = {"base_model": args.base_model, "examples": n_rows, "train_examples": len(train_data),
               "val_examples": len(val_data), "split": "template_group", "template_groups": n_groups,
               "epochs": args.epochs, "lr": args.lr, "max_length": args.max_length,
               "class_weights": args.class_weights, "train_loss": result.training_loss}
    if val_data:
        final = trainer.evaluate()  # the best checkpoint, which load_best_model_at_end restored
        metrics |= {"val_loss_after": final["eval_loss"], "val_f1_after": final.get("eval_f1"),
                    "best_checkpoint": trainer.state.best_model_checkpoint}

    temporary = args.run_dir / "model_tmp"
    shutil.rmtree(temporary, ignore_errors=True)
    trainer.model.save_pretrained(temporary, safe_serialization=True)
    # Saved in tokenizer_config.json, so quick_score() reads messages at the length the model was trained on.
    tokenizer.model_max_length = args.max_length
    tokenizer.save_pretrained(temporary)
    (temporary / "metrics.json").write_text(json.dumps(metrics, indent=2))
    args.model_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(args.model_dir)
    shutil.rmtree(checkpoints, ignore_errors=True)
    print(f"Model ready: {args.model_dir}\n{json.dumps(metrics, indent=2)}", flush=True)
    return trainer.model


if __name__ == "__main__":
    main()
