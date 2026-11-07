"""QLoRA fine-tuning of the base LLM. Runs on a GPU node through cluster/finetune.sbatch.

The result is a LoRA adapter, which vLLM serves next to the base model (see serve_llm.sbatch).
The adapter only appears in its final folder when training finished, so a half-trained one can't be served.

Files for the web app's charts:
    runs/<name>/metrics.jsonl     one line per logged step, flushed straight away
    adapters/<name>/eval.json     adapter on and off, on held-out labelled rows. Written after the adapter is saved.
"""
import argparse
import json
import math
import random
import re
import shutil
import time
from pathlib import Path

POINTS_PER_RUN = 100      # logged training points, whatever the dataset size
EVALS_PER_RUN = 10
EVAL_MAX_ROWS = 200       # generating answers is much slower than training steps
EVAL_BATCH_SIZE = 8


def template_options(tokenizer) -> dict:
    """Thinking off for templates that have the switch (hybrid Qwen3), matching how the web app serves them.

    Other templates get nothing, because some tokenizers refuse options they don't know.
    """
    return {"enable_thinking": False} if "enable_thinking" in str(getattr(tokenizer, "chat_template", None) or "") else {}


def encode_example(tokenizer, example: dict, max_length: int) -> dict | None:
    """Tokenise one chat. Only assistant turns get labels, because those are what the model should learn to write.

    Returns None if truncation removed every assistant turn.
    """
    messages, tools = example["messages"], example.get("tools")
    options = template_options(tokenizer)

    def render(upto: int, generation_prompt: bool = False) -> str:
        return tokenizer.apply_chat_template(messages[:upto], tools=tools, tokenize=False,
                                             add_generation_prompt=generation_prompt, **options)

    full = render(len(messages))
    spans = []
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix, upto = render(i, generation_prompt=True), render(i + 1)
        if not (upto.startswith(prefix) and full.startswith(upto)):
            raise ValueError("The chat template did not render this example's turns in order: "
                             f"{json.dumps(message, ensure_ascii=False)[:200]}")
        spans.append((len(prefix), len(upto)))

    enc = tokenizer(full, truncation=True, max_length=max_length, return_offsets_mapping=True, add_special_tokens=False)
    labels = [
        token if any(start <= a and b <= end for start, end in spans) else -100
        for token, (a, b) in zip(enc["input_ids"], enc["offset_mapping"])
    ]
    if all(label == -100 for label in labels):
        return None
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}


def collate(batch: list[dict], pad_token_id: int):
    import torch

    width = max(len(row["input_ids"]) for row in batch)

    def pad(key: str, value: int):
        return torch.tensor([row[key] + [value] * (width - len(row[key])) for row in batch], dtype=torch.long)

    return {"input_ids": pad("input_ids", pad_token_id), "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", -100)}


def label_of(example: dict) -> str | None:
    """The answer in a row made from {"text", "label"} data. Chat rows have no single answer to score."""
    messages = example.get("messages") or []
    if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
        return None
    return parse_risk(messages[2].get("content"))


def parse_risk(reply: str | None) -> str | None:
    """likely_scam or likely_genuine, or None if the model wrote something else."""
    found = re.findall(r"likely_scam|likely_genuine", reply or "")
    return found[0] if found and len(set(found)) == 1 else None


def split(rows: list[dict], val_ratio: float, seed: int) -> tuple[list[dict], list[dict]]:
    """Rows with a "label" are split per class, so a small split can't end up with only one class."""
    rows = rows[:]
    rng = random.Random(seed)
    rng.shuffle(rows)
    if len(rows) < 10 or val_ratio <= 0:
        return rows, []
    classes: dict = {}
    for row in rows:
        classes.setdefault(row.get("label"), []).append(row)
    train, val = [], []
    for members in classes.values():
        n_val = int(len(members) * val_ratio)
        if n_val == 0 and len(members) >= 2 and len(classes) > 1:
            n_val = 1
        val += members[:n_val]
        train += members[n_val:]
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def total_steps(n_train: int, batch_size: int, grad_accum: int, epochs: float) -> int:
    return max(1, math.ceil(max(1, math.ceil(n_train / batch_size) // grad_accum) * epochs))


def cadence(steps: int) -> tuple[int, int]:
    """(logging steps, evaluation steps), so small and large datasets both chart well."""
    return max(1, steps // POINTS_PER_RUN), max(1, steps // EVALS_PER_RUN)


def metrics_row(logs: dict, step: int, max_steps: int, now: float) -> dict | None:
    """One metrics.jsonl line. Timing summaries that the Trainer also logs are left out."""
    row = {"step": step, "total_steps": max_steps, "epoch": logs.get("epoch"), "time": round(now, 1)}
    if "eval_loss" in logs:
        return row | {"val_loss": logs["eval_loss"]}
    if "loss" in logs:
        return row | {"loss": logs["loss"], "learning_rate": logs.get("learning_rate"),
                      "grad_norm": logs.get("grad_norm")}
    return None


def write_json(path: Path, data) -> None:
    """Via a temporary file, so a reader never sees half of it."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    temporary.rename(path)


def generate_risks(model, tokenizer, examples: list[dict]) -> list[str]:
    """The model's reply to each example, with its answer removed from the prompt."""
    import torch

    tokenizer.padding_side = "left"  # generation continues from the end of each row
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    replies = []
    for start in range(0, len(examples), EVAL_BATCH_SIZE):
        prompts = [tokenizer.apply_chat_template(e["messages"][:-1], tokenize=False, add_generation_prompt=True,
                                                 **template_options(tokenizer))
                   for e in examples[start:start + EVAL_BATCH_SIZE]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=32, do_sample=False, pad_token_id=pad)
        replies += tokenizer.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return replies


def quick_classification(model, tokenizer, held_out: list[dict], source: str, seed: int) -> dict:
    """Both models answer the same rows. The laptop works out the metrics from these answers."""
    labelled = [{"example": e, "label": label_of(e)} for e in held_out if label_of(e)]
    if not held_out:
        return {"status": "not_available", "reason": "No rows were held out, because the validation ratio is 0 "
                                                     "or the dataset has under 10 rows."}
    if not labelled:
        return {"status": "not_available",
                "reason": f"The {source} rows are chat format, so they have no scam or genuine label to score."}
    chosen = labelled
    if len(labelled) > EVAL_MAX_ROWS:
        chosen = split(labelled, EVAL_MAX_ROWS / len(labelled), seed)[1]
    examples = [row["example"] for row in chosen]
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    adapter_replies = generate_risks(model, tokenizer, examples)
    with model.disable_adapter():
        base_replies = generate_risks(model, tokenizer, examples)
    return {"status": "ok", "source": source, "total_rows": len(labelled), "rows": [
        {"text": row["example"]["messages"][1]["content"].removeprefix("MESSAGE:\n"), "label": row["label"],
         "base": parse_risk(base), "adapter": parse_risk(adapter), "base_raw": base[:200], "adapter_raw": adapter[:200]}
        for row, base, adapter in zip(chosen, base_replies, adapter_replies)]}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, help="params.json from the app. Command-line values override it.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--test-dataset", type=Path, help="Scored after training instead of the validation rows")
    parser.add_argument("--run-dir", type=Path, required=True, help="Checkpoints and notes for this run")
    parser.add_argument("--adapter-dir", type=Path, required=True, help="Where the finished adapter goes")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--scheduler", default="linear")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-quantize", action="store_true", help="Skip 4-bit loading (for CPU smoke tests)")
    known, _ = parser.parse_known_args(argv)
    if known.config:
        config = json.loads(known.config.read_text())
        parser.set_defaults(**{a.dest: config[a.dest] for a in parser._actions if a.dest in config and not a.required})
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()

    # Imported here so the helpers above can be tested without torch.
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    args.run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    examples = [json.loads(line) for line in args.dataset.read_text().splitlines() if line.strip()]
    rows = []
    for example in examples:
        if encoded := encode_example(tokenizer, example, args.max_length):
            rows.append({**encoded, "example": example, "label": label_of(example)})
    if not rows:
        raise SystemExit(f"Every example lost its assistant turns at --max-length {args.max_length}.")
    print(f"{len(rows)} of {len(examples)} examples usable", flush=True)
    train_rows, val_rows = split(rows, args.val_ratio, args.seed)

    def load_base():
        if args.no_quantize:
            return AutoModelForCausalLM.from_pretrained(args.model)
        return AutoModelForCausalLM.from_pretrained(
            args.model, device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16),
        )

    # A job requeued during the evaluation already has its adapter, so it only needs to finish evaluating.
    if (args.adapter_dir / "adapter_config.json").exists():
        print(f"Adapter already trained: {args.adapter_dir}", flush=True)
        model = PeftModel.from_pretrained(load_base(), args.adapter_dir)
    else:
        model = train(args, load_base(), tokenizer, train_rows, val_rows, len(rows))

    # After the adapter is safe, so a failure or a time limit here can't lose the training.
    eval_file = args.adapter_dir / "eval.json"
    if not eval_file.exists():
        try:
            if args.test_dataset:
                held_out = [json.loads(line) for line in args.test_dataset.read_text().splitlines() if line.strip()]
                source = "test"
            else:
                held_out, source = [row["example"] for row in val_rows], "validation"
            result = quick_classification(model, tokenizer, held_out, source, args.seed)
        except Exception as e:
            print(f"Evaluation failed, but the adapter is saved: {e!r}", flush=True)
            result = {"status": "failed", "error": repr(e)}
        write_json(eval_file, result)
        print(f"Evaluation: {result['status']}", flush=True)


def train(args, base, tokenizer, train_rows, val_rows, n_rows):
    """Train and save the adapter. Returns the model, still holding it."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainerCallback, TrainingArguments
    from transformers.trainer_utils import get_last_checkpoint

    if not args.no_quantize:
        base = prepare_model_for_kbit_training(
            base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    # Attention layers only: vLLM can't serve an adapter that adds tokens or replaces the embeddings.
    model = get_peft_model(base, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
    model.print_trainable_parameters()

    metrics_file = args.run_dir / "metrics.jsonl"

    class MetricsLogger(TrainerCallback):
        def on_log(self, _args, state, control, logs=None, **kwargs):
            if row := metrics_row(logs or {}, state.global_step, state.max_steps, time.time()):
                with metrics_file.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                    f.flush()

    steps = total_steps(len(train_rows), args.batch_size, args.grad_accum, args.epochs)
    logging_steps, eval_steps = cadence(steps)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    checkpoints = args.run_dir / "checkpoints"
    training = TrainingArguments(
        output_dir=str(checkpoints),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        warmup_steps=int(steps * args.warmup_ratio),
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.scheduler,
        logging_steps=logging_steps,
        logging_first_step=True,
        eval_strategy="steps" if val_rows else "no",
        eval_steps=eval_steps,
        # A pre-empted job restarts from the latest checkpoint. Keeping one saves scratch space.
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=1,
        bf16=not args.no_quantize,
        use_cpu=args.no_quantize,
        seed=args.seed,
        report_to=[],
        remove_unused_columns=False,
        label_names=["labels"],
    )
    trainer = Trainer(model=model, args=training, train_dataset=train_rows, eval_dataset=val_rows or None,
                      data_collator=lambda batch: collate(batch, pad_token_id), callbacks=[MetricsLogger()])

    # Measured once before training, so metrics.json can show whether fine-tuning helped at all.
    before_file = args.run_dir / "eval_before.json"
    resume_from = get_last_checkpoint(str(checkpoints)) if checkpoints.is_dir() else None
    if val_rows and not before_file.exists():
        before_file.write_text(json.dumps(trainer.evaluate()["eval_loss"]))
    print(f"Resuming from {resume_from}" if resume_from else "Starting training", flush=True)
    result = trainer.train(resume_from_checkpoint=resume_from)

    metrics = {
        "base_model": args.model,
        "examples": n_rows,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "train_loss": result.training_loss,
    }
    if val_rows:
        metrics["val_loss_before"] = json.loads(before_file.read_text())
        metrics["val_loss_after"] = trainer.evaluate()["eval_loss"]

    temporary = args.run_dir / "adapter_tmp"
    shutil.rmtree(temporary, ignore_errors=True)
    model.save_pretrained(temporary, safe_serialization=True)
    (temporary / "metrics.json").write_text(json.dumps(metrics, indent=2))
    args.adapter_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary.rename(args.adapter_dir)
    shutil.rmtree(checkpoints, ignore_errors=True)  # large, and the adapter is what we keep
    print(f"Adapter ready: {args.adapter_dir}\n{json.dumps(metrics, indent=2)}", flush=True)
    return model


if __name__ == "__main__":
    main()
