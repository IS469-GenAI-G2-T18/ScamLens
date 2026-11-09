# quick_score training data

```
training/
├── sg_quick_score_train.csv   ← train on this (built)
├── sg_quick_score_test.csv    ← score on this, never train or tune on it (built)
└── sources/                   ← raw inputs; edit these, then rebuild
    ├── sg_benchmark.csv
    ├── sg_drafted.csv
    ├── sg_messages.csv
    ├── sg_messages_expanded.csv
    └── uci_sms_spam
```

## Files

| File | Rows (scam / genuine) | What it is |
|---|---|---|
| `sg_quick_score_train.csv` | 1,901 (650 / 1,251) | Training set: `sg_messages_expanded.csv` (seed + 500 of the NUS chat rows) + reviewed `sg_drafted.csv` rows + `sg_benchmark.csv` synthetic rows (at most 4 per template) + 300 generated bank alerts (`source_file=generated_bank_alerts`) |
| `sg_quick_score_test.csv` | 178 (104 / 74) | Held-out test set: the hand-written `sg_benchmark.csv` core rows (20 scam types, 25 adversarial variants) |
| `sources/sg_benchmark.csv` | 1,000 (584 / 416) | Singapore benchmark. `subset=core` goes to test, `subset=synthetic` to training |
| `sources/sg_drafted.csv` | 592 (206 / 386), all reviewed | Rows drafted by Claude to balance the labels' writing style. Only rows with `origin=llm_reviewed` go into training; new drafts are `origin=llm_draft` until someone checks them |
| `sources/sg_messages.csv` | 50 | Seed Singapore messages. Also used by tests |
| `sources/sg_messages_expanded.csv` | 1,050 | Seed + 1,000 NUS SMS corpus ham, from `scripts/fetch_nus_corpus.py --merge-seed` |
| `sources/uci_sms_spam` | 5,574 (747 / 4,827) | UCI SMS Spam Collection (`label<TAB>text`, no header). Used by the TF-IDF path only; BERT runs scored the same with and without it |

All CSVs use `id,text,label,...` with `label` = `scam` or `genuine`.

## Rebuild and train

```bash
python scripts/prepare_quick_score_data.py      # rebuilds the two sg_quick_score_* files (seeded) and prints a report
python scripts/prepare_quick_score_data.py --report-only   # the report alone, for the current files
python scripts/train_quick_score.py --sg-weight 5   # TF-IDF; defaults to sg_quick_score_train.csv + sources/uci_sms_spam
python scripts/train_quick_score.py --arch hf       # DistilBERT (GPU recommended)
```

- `--sg-weight` multiplies every file with `sg` in its name. The default of 25 makes the Singapore rows
  about 50 times heavier than UCI, and 5 keeps UCI useful. The `hf` path ignores weights.
- The linear model goes to `mcp/data/quick_score/linear_model.json` and BERT goes to
  `mcp/data/quick_score/hf_model/`. Add `--output <path>` to try a model without replacing the live one.

## Keeping the data useful

The report at the end of every rebuild shows, per label, how many rows start with `Brand:`, have a link or a
phone number, and how many template groups they form. It also says which targets the data misses:

- the `Brand:` share differs by at most 10 points between labels;
- at least 15% of genuine rows have a link;
- every scam type in the test set has at least 15 training rows.

These are there because the model learns whatever separates the labels most easily. When nearly every scam starts
with `Brand:` and has a link and the genuine rows are personal chat, BERT learns "sounds like a company" means scam,
and flags real bank and government alerts. `--max-per-template` (default 4) stops one `sg_benchmark.csv` template,
such as the same message with the agency name swapped, from filling the training set. The generated bank alerts are
exempt: they come in matched genuine/scam pairs that differ only in the request.

When drafting rows for `sources/sg_drafted.csv`, write from scam and notice categories, not from test errors, and
keep `origin=llm_draft` until a person has checked the label and text.

## Keeping the test honest

- `prepare_quick_score_data.py` drops any training row that nearly copies (≥ 0.85 similarity) a test
  row, a `data/test_messages.jsonl` message, or a `data/probe_set.jsonl` or `data/holdout_set.jsonl` row.
- BERT validation keeps each template group on one side of the split
  (`group_split` in `cluster/quick_score_train.py`), so validation F1 isn't won by remembering a near-copy.
- While iterating, use `data/probe_set.jsonl` as the web app's test file, check once with `data/holdout_set.jsonl`,
  and use `sg_quick_score_test.csv` only for the final score. `data/dev_set.csv` can't score quick_score: its rows
  are `sg_benchmark.csv` synthetic rows, which are in training.
- Don't add test rows to training or to the LLM fine-tune data, and don't tune prompts or thresholds on them.
  Try changes on the training data and use the test set only for final scores.

## Train from the web app

Open the web app, go to **Fine-tune** and pick **quick_score** at the top.

1. Choose **TF-IDF (this laptop)** or **BERT (cluster GPU)**. BERT needs the cluster connection and setup on the Cluster page.
2. Add `sg_quick_score_train.csv` as the training file (add `sources/uci_sms_spam` only for TF-IDF) and
   a test file (see above for which one). Pick a preset or set each setting yourself.
3. BERT runs stream training loss, validation loss, validation F1 and learning rate while they train. When a BERT
   run finishes, click **Download to this laptop**.
4. Open the run to see its test scores next to the **live** model's scores on the same rows. Click
   **Use this model** only if it's better. **Undo last switch** puts the previous model back.

Trained models stay in `mcp/data/quick_score/candidates/<name>/` (git-ignored) until you use one. Using a TF-IDF model
overwrites `linear_model.json`; using a BERT model writes `hf_model/`.
