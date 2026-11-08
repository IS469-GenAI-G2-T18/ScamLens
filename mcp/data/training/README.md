# quick_score training data

```
training/
├── sg_quick_score_train.csv   ← train on this (built)
├── sg_quick_score_test.csv    ← score on this, never train or tune on it (built)
└── sources/                   ← raw inputs; edit these, then rebuild
    ├── sg_benchmark.csv
    ├── sg_messages.csv
    ├── sg_messages_expanded.csv
    └── uci_sms_spam
```

## Files

| File | Rows (scam / genuine) | What it is |
|---|---|---|
| `sg_quick_score_train.csv` | 2,171 (661 / 1,510) | Training set: `sg_messages_expanded.csv` + `sg_benchmark.csv` synthetic rows + 300 generated bank alerts (`source_file=generated_bank_alerts`) |
| `sg_quick_score_test.csv` | 178 (104 / 74) | Held-out test set: the hand-written `sg_benchmark.csv` core rows (20 scam types, 25 adversarial variants) |
| `sources/sg_benchmark.csv` | 1,000 (584 / 416) | Singapore benchmark. `subset=core` goes to test, `subset=synthetic` to training |
| `sources/sg_messages.csv` | 50 | Seed Singapore messages. Also used by tests |
| `sources/sg_messages_expanded.csv` | 1,050 | Seed + 1,000 NUS SMS corpus ham, from `scripts/fetch_nus_corpus.py --merge-seed` |
| `sources/uci_sms_spam` | 5,574 (747 / 4,827) | UCI SMS Spam Collection (`label<TAB>text`, no header). Passed next to the training set |

All CSVs use `id,text,label,...` with `label` = `scam` or `genuine`.

## Rebuild and train

```bash
python scripts/prepare_quick_score_data.py      # rebuilds the two sg_quick_score_* files (seeded)
python scripts/train_quick_score.py --sg-weight 5   # TF-IDF; defaults to sg_quick_score_train.csv + sources/uci_sms_spam
python scripts/train_quick_score.py --arch hf       # DistilBERT (GPU recommended)
```

- `--sg-weight` multiplies every file with `sg` in its name. The default of 25 makes the Singapore rows
  about 50 times heavier than UCI, and 5 keeps UCI useful. The `hf` path ignores weights.
- The linear model goes to `mcp/data/quick_score/linear_model.json` and BERT goes to
  `mcp/data/quick_score/hf_model/`. Add `--output <path>` to try a model without replacing the live one.

## Keeping the test honest

- `prepare_quick_score_data.py` drops any training row that nearly copies (≥ 0.85 similarity) a test
  row or a `data/test_messages.jsonl` message.
- Don't add test rows to training or to the LLM fine-tune data, and don't tune prompts or thresholds on them.
  Try changes on the training data and use the test set only for final scores.
