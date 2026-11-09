"""Train and evaluate the ScamLens quick_score classifier (Member 3).

By default, trains on (see mcp/data/training/README.md):
- `mcp/data/training/sg_quick_score_train.csv` (Singapore scam and genuine messages, built by
  `scripts/prepare_quick_score_data.py`)
- `mcp/data/training/sources/uci_sms_spam` (5,574 SMS spam/ham messages)
Score the final model on `mcp/data/training/sg_quick_score_test.csv`, which is never trained on.

Supports two architectures:
1. `--arch linear` (default, fast CPU):
   Word + char_wb TF-IDF n-grams + ScamLens structural wording features + L2 Logistic Regression.
   Exports a portable JSON artifact to `mcp/data/quick_score/linear_model.json` that runs in pure
   Python/NumPy with zero extra runtime dependencies.

2. `--arch hf` (GPU / cluster recommended):
   Fine-tunes a HuggingFace SequenceClassification transformer (e.g. `distilbert-base-uncased`
   or `roberta-base`) and saves weights to `mcp/data/quick_score/hf_model/`.

Usage examples:
    python scripts/train_quick_score.py
    python scripts/train_quick_score.py --sg-weight 5
    python scripts/train_quick_score.py --data mcp/data/training/sources/sg_messages.csv mcp/data/training/sources/uci_sms_spam
    python scripts/train_quick_score.py --arch hf --base-model distilbert-base-uncased --epochs 3
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MCP_DIR = ROOT / "mcp"
if str(MCP_DIR) not in sys.path:
    sys.path.insert(0, str(MCP_DIR))

from scamlens_tools.quick_score import (  # noqa: E402
    DEFAULT_HF_DIR,
    DEFAULT_LINEAR_JSON,
    _BASE_INTERCEPT,
    extract_structural_features,
    reset_cache,
)

TRAINING_DIR = MCP_DIR / "data" / "training"
SOURCES_DIR = TRAINING_DIR / "sources"
DEFAULT_DATASETS = [
    TRAINING_DIR / "sg_quick_score_train.csv",
    SOURCES_DIR / "uci_sms_spam",
]

POSITIVE_LABELS = {"1", "true", "yes", "scam", "spam", "phishing", "smishing", "fraud", "malicious", "likely_scam"}
NEGATIVE_LABELS = {"0", "false", "no", "genuine", "ham", "legit", "legitimate", "benign", "safe", "likely_genuine"}
TEXT_CANDIDATES = ("text", "message", "body", "sms", "content", "v2")
LABEL_CANDIDATES = ("label", "is_scam", "target", "class", "category", "v1")


def parse_label(val) -> int | None:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        if val in (0, 1):
            return int(val)
    s = str(val).strip().lower()
    if s in POSITIVE_LABELS:
        return 1
    if s in NEGATIVE_LABELS:
        return 0
    return None


def load_dataset(path: Path, text_col: str | None = None, label_col: str | None = None) -> tuple[list[str], np.ndarray]:
    """Load (texts, labels) from .jsonl, .json, .csv, .tsv, or headerless label\\ttext files (uci_sms_spam)."""
    suffix = path.suffix.lower()
    texts: list[str] = []
    labels: list[int] = []

    if suffix == "" or suffix == ".txt":
        # Check if headerless tab-separated format like `uci_sms_spam` ("ham\tGo until jurong point...")
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line.strip() or "\t" not in line:
                    continue
                lbl_raw, txt = line.split("\t", 1)
                y = parse_label(lbl_raw)
                if y is not None and txt.strip():
                    texts.append(txt.strip())
                    labels.append(y)
        print(f"Loaded {len(texts)} messages from {path.name} (scam={sum(labels)}, genuine={len(labels) - sum(labels)})")
        return texts, np.asarray(labels, dtype=np.int64)

    rows: list[dict] = []
    if suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    elif suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
            rows = data if isinstance(data, list) else data.get("data", [])
    elif suffix in {".csv", ".tsv"}:
        delim = "\t" if suffix == ".tsv" else ","
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f, delimiter=delim))
    else:
        raise ValueError(f"Unsupported dataset format {suffix!r}; use .csv, .tsv, .jsonl, .json, or tab-separated text")

    if not rows:
        raise ValueError(f"No rows found in {path}")

    sample = rows[0]
    t_col = text_col or next((c for c in TEXT_CANDIDATES if c in sample), None)
    l_col = label_col or next((c for c in LABEL_CANDIDATES if c in sample), None)
    if not t_col or not l_col:
        raise ValueError(
            f"Could not auto-detect text/label columns from {list(sample.keys())}. "
            "Pass --text-col and --label-col explicitly."
        )

    skipped = 0
    for r in rows:
        t = str(r.get(t_col) or "").strip()
        y = parse_label(r.get(l_col))
        if not t or y is None:
            skipped += 1
            continue
        texts.append(t)
        labels.append(y)

    if skipped:
        print(f"Skipped {skipped} rows with missing text or unrecognised label.")
    print(f"Loaded {len(texts)} messages from {path.name} (scam={sum(labels)}, genuine={len(labels) - sum(labels)})")
    return texts, np.asarray(labels, dtype=np.int64)


def load_multiple_datasets(
    paths: list[Path],
    text_col: str | None = None,
    label_col: str | None = None,
    sg_weight: float = 25.0,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Load multiple dataset files and return (texts, labels, sample_weights, is_sg_mask)."""
    all_texts: list[str] = []
    all_labels: list[int] = []
    all_weights: list[float] = []
    is_sg: list[bool] = []

    for p in paths:
        t_list, y_arr = load_dataset(p, text_col=text_col, label_col=label_col)
        sg_flag = "sg" in p.name.lower() or len(t_list) <= 200
        w = sg_weight if (sg_flag and len(paths) > 1) else 1.0
        all_texts.extend(t_list)
        all_labels.extend(y_arr.tolist())
        all_weights.extend([w] * len(t_list))
        is_sg.extend([sg_flag] * len(t_list))

    return (
        all_texts,
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_weights, dtype=np.float64),
        np.asarray(is_sg, dtype=bool),
    )


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(np.int64)
    tp = int(np.sum((preds == 1) & (y_true == 1)))
    tn = int(np.sum((preds == 0) & (y_true == 0)))
    fp = int(np.sum((preds == 1) & (y_true == 0)))
    fn = int(np.sum((preds == 0) & (y_true == 1)))

    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    brier = float(np.mean((probs - y_true) ** 2))

    pos = probs[y_true == 1]
    neg = probs[y_true == 0]
    if len(pos) > 0 and len(neg) > 0:
        auc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    else:
        auc = float("nan")

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "brier": round(brier, 4),
    }


def print_rq4_cascade_table(y_true: np.ndarray, probs: np.ndarray, title: str = "RQ4 Cost-Aware Cascade Threshold Analysis") -> None:
    """RQ4 Cost-Aware Cascade analysis: how many messages can quick_score resolve without the LLM?"""
    print(f"\n--- {title} ---")
    print(f"{'Thresholds (low, high)':<24} {'Handled Fast (%)':<18} {'Routed to S4 (%)':<18} {'Fast-Path Acc':<15}")
    for low, high in [(0.15, 0.85), (0.20, 0.80), (0.25, 0.75), (0.30, 0.70)]:
        fast_mask = (probs <= low) | (probs >= high)
        coverage = float(np.mean(fast_mask))
        if np.any(fast_mask):
            fast_preds = (probs[fast_mask] >= high).astype(np.int64)
            fast_acc = float(np.mean(fast_preds == y_true[fast_mask]))
        else:
            fast_acc = float("nan")
        print(f"({low:.2f}, {high:.2f}){'':<12} {coverage * 100:>6.1f}%{'':<11} {(1 - coverage) * 100:>6.1f}%{'':<11} {fast_acc:>6.4f}")


# ---------------------------------------------------------------------------
# Fast Sparse-Row TF-IDF + L2 Logistic Regression Trainer (Pure NumPy)
# ---------------------------------------------------------------------------
def _build_sparse_tfidf(
    texts: list[str],
    ngram_range: tuple[int, int],
    analyzer: str,
    max_features: int,
    doc_weights: np.ndarray | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    """Fit sublinear TF-IDF and return sparse rows [(indices, values), ...] and portable JSON spec."""
    from scamlens_tools.quick_score import _tokenize_ngrams

    n_docs = len(texts)
    df_counts: dict[str, float] = {}
    raw_df: dict[str, int] = {}
    doc_tokens: list[dict[str, int]] = []

    for i, t in enumerate(texts):
        counts: dict[str, int] = {}
        for ng in _tokenize_ngrams(t, ngram_range, analyzer):
            counts[ng] = counts.get(ng, 0) + 1
        doc_tokens.append(counts)
        w = float(doc_weights[i]) if doc_weights is not None else 1.0
        for ng in counts:
            df_counts[ng] = df_counts.get(ng, 0.0) + w
            raw_df[ng] = raw_df.get(ng, 0) + 1

    min_df = 2.0 if n_docs >= 20 else 1.0
    candidates = [(w_df, term) for term, w_df in df_counts.items() if w_df >= min_df]
    candidates.sort(key=lambda x: (-x[0], x[1]))
    selected = [term for _, term in candidates[:max_features]]
    vocab = {term: i for i, term in enumerate(selected)}
    idf = [math.log((1.0 + n_docs) / (1.0 + raw_df[term])) + 1.0 for term in selected]

    sparse_rows: list[tuple[np.ndarray, np.ndarray]] = []
    for counts in doc_tokens:
        idxs = []
        vals = []
        for term, c in counts.items():
            idx = vocab.get(term)
            if idx is not None:
                idxs.append(idx)
                vals.append((1.0 + math.log(c)) * idf[idx])
        if idxs:
            v_arr = np.asarray(vals, dtype=np.float64)
            norm = float(np.linalg.norm(v_arr))
            if norm > 0:
                v_arr /= norm
            sparse_rows.append((np.asarray(idxs, dtype=np.int64), v_arr))
        else:
            sparse_rows.append((np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)))

    spec = {
        "analyzer": analyzer,
        "ngram_range": list(ngram_range),
        "sublinear_tf": True,
        "vocab": vocab,
        "idf": [round(v, 6) for v in idf],
    }
    return sparse_rows, spec


def _combine_sparse_features(
    word_rows: list[tuple[np.ndarray, np.ndarray]],
    n_word: int,
    char_rows: list[tuple[np.ndarray, np.ndarray]],
    n_char: int,
    struct_dense: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Flatten sparse rows into CSR-like arrays (doc_ids, col_ids, vals) for fast vectorized matmul."""
    doc_ids_list: list[np.ndarray] = []
    col_ids_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []

    for d_idx, ((w_idx, w_val), (c_idx, c_val), s_vec) in enumerate(zip(word_rows, char_rows, struct_dense)):
        s_nz = np.flatnonzero(s_vec)
        cols = np.concatenate([w_idx, c_idx + n_word, s_nz + n_word + n_char])
        vals = np.concatenate([w_val, c_val, s_vec[s_nz]])
        if len(cols):
            doc_ids_list.append(np.full(len(cols), d_idx, dtype=np.int64))
            col_ids_list.append(cols)
            vals_list.append(vals)

    total_dim = n_word + n_char + struct_dense.shape[1]
    if not doc_ids_list:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), total_dim
    return (
        np.concatenate(doc_ids_list),
        np.concatenate(col_ids_list),
        np.concatenate(vals_list),
        total_dim,
    )


def _fit_sparse_logreg(
    doc_ids: np.ndarray,
    col_ids: np.ndarray,
    vals: np.ndarray,
    n_docs: int,
    n_features: int,
    y: np.ndarray,
    sample_weights: np.ndarray | None = None,
    l2_c: float = 2.5,
    lr: float = 0.25,
    steps: int = 450,
    init_struct_w: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    w = np.zeros(n_features, dtype=np.float64)
    b = _BASE_INTERCEPT
    if init_struct_w is not None and len(init_struct_w) <= n_features:
        w[-len(init_struct_w) :] = init_struct_w

    base_w = sample_weights if sample_weights is not None else np.ones(n_docs, dtype=np.float64)
    pos_weight_sum = float(np.sum(base_w[y == 1]))
    neg_weight_sum = float(np.sum(base_w[y == 0]))
    total_w = pos_weight_sum + neg_weight_sum
    class_factor = np.where(
        y == 1,
        total_w / max(1e-6, 2.0 * pos_weight_sum),
        total_w / max(1e-6, 2.0 * neg_weight_sum),
    )
    eff_w = base_w * class_factor
    eff_w /= np.mean(eff_w)

    m_w = np.zeros(n_features, dtype=np.float64)
    v_w = np.zeros(n_features, dtype=np.float64)
    m_b, v_b = 0.0, 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    reg = 1.0 / max(1e-6, l2_c * n_docs)

    for t in range(1, steps + 1):
        z = np.full(n_docs, b, dtype=np.float64)
        np.add.at(z, doc_ids, vals * w[col_ids])
        z = np.clip(z, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        err = (p - y) * eff_w

        grad_w = reg * w
        np.add.at(grad_w, col_ids, vals * err[doc_ids])
        grad_w /= n_docs
        grad_b = float(np.mean(err))

        m_w = beta1 * m_w + (1 - beta1) * grad_w
        v_w = beta2 * v_w + (1 - beta2) * (grad_w * grad_w)
        m_b = beta1 * m_b + (1 - beta1) * grad_b
        v_b = beta2 * v_b + (1 - beta2) * (grad_b * grad_b)

        m_w_hat = m_w / (1 - beta1**t)
        v_w_hat = v_w / (1 - beta2**t)
        m_b_hat = m_b / (1 - beta1**t)
        v_b_hat = v_b / (1 - beta2**t)

        step_lr = lr * (0.996**t)
        w -= step_lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
        b -= step_lr * m_b_hat / (math.sqrt(v_b_hat) + eps)

    return w, b


def _build_artifact(
    texts: list[str],
    labels: np.ndarray,
    weights: np.ndarray,
    max_word_features: int = 3500,
    max_char_features: int = 3500,
    prior_blend: float = 0.35,
    l2_c: float = 2.5,
    lr: float = 0.25,
    steps: int = 450,
) -> dict:
    from scamlens_tools.quick_score import FEATURES

    word_rows, word_spec = _build_sparse_tfidf(texts, (1, 2), "word", max_word_features, doc_weights=weights)
    char_rows, char_spec = _build_sparse_tfidf(texts, (3, 5), "char_wb", max_char_features, doc_weights=weights)
    struct_mat = np.vstack([extract_structural_features(t)[0] for t in texts])

    n_word = len(word_spec["vocab"])
    n_char = len(char_spec["vocab"])
    doc_ids, col_ids, vals, total_dim = _combine_sparse_features(word_rows, n_word, char_rows, n_char, struct_mat)

    init_struct = np.asarray([w for _, _, w, _ in FEATURES], dtype=np.float64)
    w, b = _fit_sparse_logreg(
        doc_ids, col_ids, vals, len(texts), total_dim, labels,
        sample_weights=weights, init_struct_w=init_struct, l2_c=l2_c, lr=lr, steps=steps,
    )

    word_spec["weights"] = [round(float(x), 6) for x in w[:n_word]]
    char_spec["weights"] = [round(float(x), 6) for x in w[n_word : n_word + n_char]]
    struct_w = [round(float(x), 6) for x in w[n_word + n_char :]]

    return {
        "model_name": "tfidf-logreg-scamlens",
        "intercept": round(float(b), 6),
        "platt_a": 1.0,
        "platt_b": 0.0,
        "structural_prior_blend": prior_blend,
        "vectorizers": [word_spec, char_spec],
        "structural_weights": struct_w,
    }


def train_linear(
    texts: list[str],
    labels: np.ndarray,
    output_path: Path,
    val_ratio: float = 0.2,
    max_word_features: int = 3500,
    max_char_features: int = 3500,
    sample_weights: np.ndarray | None = None,
    is_sg_mask: np.ndarray | None = None,
    seed: int = 42,
    l2_c: float = 2.5,
    lr: float = 0.25,
    steps: int = 450,
    prior_blend: float = 0.35,
) -> dict:
    from scamlens_tools.quick_score import _score_with_linear_json

    rng = np.random.default_rng(seed)
    n_total = len(texts)
    weights = sample_weights if sample_weights is not None else np.ones(n_total, dtype=np.float64)
    sg_mask = is_sg_mask if is_sg_mask is not None else np.zeros(n_total, dtype=bool)

    # Stratified train/val split
    indices = np.arange(n_total)
    rng.shuffle(indices)
    split = int(n_total * (1.0 - val_ratio)) if n_total >= 10 else n_total
    train_idx = indices[:split]
    val_idx = indices[split:] if split < n_total else indices

    # 1. Fit on train split & evaluate on held-out validation split
    val_artifact = _build_artifact(
        [texts[i] for i in train_idx],
        labels[train_idx],
        weights[train_idx],
        max_word_features=max_word_features,
        max_char_features=max_char_features,
        prior_blend=prior_blend, l2_c=l2_c, lr=lr, steps=steps,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(val_artifact, f)
    reset_cache()

    val_probs = np.asarray([_score_with_linear_json(texts[i], str(output_path))["scam_prob"] for i in val_idx])
    y_val = labels[val_idx]
    metrics = compute_metrics(y_val, val_probs)
    print(f"\nOverall Validation Metrics (n={len(val_idx)}): {json.dumps(metrics)}")

    if np.any(sg_mask[val_idx]):
        sg_val_idx = [i for i in val_idx if sg_mask[i]]
        sg_probs = np.asarray([_score_with_linear_json(texts[i], str(output_path))["scam_prob"] for i in sg_val_idx])
        sg_metrics = compute_metrics(labels[sg_val_idx], sg_probs)
        print(f"SG Subset Validation Metrics (n={len(sg_val_idx)}):  {json.dumps(sg_metrics)}")

    print_rq4_cascade_table(y_val, val_probs)

    # 2. Refit final production artifact on 100% of the data so all SG examples & SMS spam inform the saved model
    if split < n_total:
        final_artifact = _build_artifact(
            texts,
            labels,
            weights,
            max_word_features=max_word_features,
            max_char_features=max_char_features,
            prior_blend=prior_blend, l2_c=l2_c, lr=lr, steps=steps,
        )
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(final_artifact, f, indent=2)
        reset_cache()
        print(f"\nSaved final production linear model (trained on all {n_total} messages) to {output_path}")

    return metrics


def train_hf(
    texts: list[str],
    labels: np.ndarray,
    output_dir: Path,
    base_model: str = "distilbert-base-uncased",
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> dict:
    try:
        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as e:
        raise RuntimeError(
            "HuggingFace training requires `torch` and `transformers`. "
            "Install them with: pip install torch transformers"
        ) from e

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    indices = np.arange(len(texts))
    rng.shuffle(indices)
    split = int(len(texts) * (1.0 - val_ratio)) if len(texts) >= 10 else len(texts)
    train_idx, val_idx = indices[:split], (indices[split:] if split < len(texts) else indices)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=2,
        id2label={0: "genuine", 1: "scam"},
        label2id={"genuine": 0, "scam": 1},
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    class MsgDataset(Dataset):
        def __init__(self, idxs):
            self.idxs = idxs

        def __len__(self):
            return len(self.idxs)

        def __getitem__(self, i):
            idx = self.idxs[i]
            enc = tokenizer(texts[idx], truncation=True, padding="max_length", max_length=256, return_tensors="pt")
            item = {k: v.squeeze(0) for k, v in enc.items()}
            item["labels"] = torch.tensor(int(labels[idx]), dtype=torch.long)
            return item

    train_loader = DataLoader(MsgDataset(train_idx), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            optimizer.step()
            total_loss += float(out.loss.item())
        print(f"Epoch {epoch}/{epochs} - loss: {total_loss / max(1, len(train_loader)):.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    reset_cache()

    from scamlens_tools.quick_score import _score_with_hf

    val_probs = np.asarray([_score_with_hf(texts[i], str(output_dir))["scam_prob"] for i in val_idx])
    y_val = labels[val_idx]
    metrics = compute_metrics(y_val, val_probs)
    print(f"\nSaved HuggingFace model to {output_dir}")
    print("Validation metrics:", json.dumps(metrics, indent=2))
    print_rq4_cascade_table(y_val, val_probs)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate ScamLens quick_score classifier.")
    parser.add_argument(
        "--data",
        type=Path,
        nargs="+",
        default=None,
        help="Paths to training dataset files (default: sg_quick_score_train.csv + sources/uci_sms_spam)",
    )
    parser.add_argument(
        "--expanded",
        action="store_true",
        help="Use expanded Singapore dataset (sg_messages_expanded.csv) instead of seed 50 rows",
    )
    parser.add_argument("--text-col", type=str, default=None, help="Column/field name for message text")
    parser.add_argument("--label-col", type=str, default=None, help="Column/field name for scam/genuine label")
    parser.add_argument("--sg-weight", type=float, default=25.0, help="Upweight factor for Singapore domain rows")
    parser.add_argument("--arch", choices=["linear", "hf"], default="linear", help="Model architecture to train")
    parser.add_argument("--base-model", type=str, default="distilbert-base-uncased", help="HF base model for --arch hf")
    parser.add_argument("--epochs", type=int, default=3, help="Epochs for --arch hf")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for --arch hf")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Fraction of data held out for validation")
    parser.add_argument("--max-word-features", type=int, default=3500, help="Linear: word n-gram vocabulary size")
    parser.add_argument("--max-char-features", type=int, default=3500, help="Linear: character n-gram vocabulary size")
    parser.add_argument("--l2-c", type=float, default=2.5, help="Linear: inverse L2 strength (higher = less regularisation)")
    parser.add_argument("--lr", type=float, default=0.25, help="Linear: gradient-descent step size")
    parser.add_argument("--steps", type=int, default=450, help="Linear: gradient-descent steps")
    parser.add_argument("--prior-blend", type=float, default=0.35, help="Linear: weight of the hand-set wording features")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None, help="Custom output path for trained artifact")
    args = parser.parse_args()

    if args.data:
        data_paths = args.data
    elif args.expanded:
        expanded_path = SOURCES_DIR / "sg_messages_expanded.csv"
        if not expanded_path.exists():
            raise SystemExit(f"Expanded dataset not found at {expanded_path}. Run python scripts/fetch_nus_corpus.py --merge-seed first.")
        data_paths = [expanded_path, SOURCES_DIR / "uci_sms_spam"]
    else:
        if not DEFAULT_DATASETS[0].exists():
            raise SystemExit(f"{DEFAULT_DATASETS[0]} not found. Build it first: python scripts/prepare_quick_score_data.py")
        data_paths = [p for p in DEFAULT_DATASETS if p.exists()]
    if not data_paths:
        raise SystemExit("No training dataset files found.")

    texts, labels, weights, is_sg = load_multiple_datasets(
        data_paths, text_col=args.text_col, label_col=args.label_col, sg_weight=args.sg_weight
    )
    if args.arch == "linear":
        out = args.output or DEFAULT_LINEAR_JSON
        train_linear(
            texts, labels, out,
            val_ratio=args.val_ratio,
            sample_weights=weights,
            is_sg_mask=is_sg,
            max_word_features=args.max_word_features,
            max_char_features=args.max_char_features,
            seed=args.seed, l2_c=args.l2_c, lr=args.lr, steps=args.steps, prior_blend=args.prior_blend,
        )
    else:
        out = args.output or DEFAULT_HF_DIR
        train_hf(
            texts, labels, out,
            base_model=args.base_model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            val_ratio=args.val_ratio,
        )


if __name__ == "__main__":
    main()

