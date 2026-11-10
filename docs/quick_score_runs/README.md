# quick_score training runs

Every model trained for the `quick_score` tool, with its settings and scores. This file is written by
`python scripts/quick_score_hub.py export`. Don't edit it by hand.

**Live model: `google-bert-v8`** (before it: `google-bert-v2`)

It was chosen on its test scores: the highest test accuracy (tied with google-bert-v6) and the highest scam recall of all the runs. Because the test set was used to choose it, its test scores are likely to be a little higher than it would get on new messages.

| Run | Base model | Training rows | Epochs | LR | Max tokens | Val F1 | Test accuracy | Test recall | Test precision | Test F1 | False positives | Model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [distilbert-v1](distilbert-v1/) | distilbert/distilbert-base-uncased | 7267 | 3 | 2e-05 | 128 | 0.969 | 0.843 | 0.933 | 0.822 | 0.874 | 21 of 74 | [danjai/scamlens-qs-distilbert-v1](https://huggingface.co/danjai/scamlens-qs-distilbert-v1) |
| [distilbert-v2](distilbert-v2/) | distilbert/distilbert-base-uncased | 7267 | 2 | 2e-05 | 128 | 0.989 | 0.820 | 0.894 | 0.816 | 0.853 | 21 of 74 | [danjai/scamlens-qs-distilbert-v2](https://huggingface.co/danjai/scamlens-qs-distilbert-v2) |
| [distilbert-v3](distilbert-v3/) | distilbert/distilbert-base-uncased | 2171 | 2 | 2e-05 | 128 | 0.970 | 0.843 | 0.913 | 0.833 | 0.872 | 19 of 74 | [danjai/scamlens-qs-distilbert-v3](https://huggingface.co/danjai/scamlens-qs-distilbert-v3) |
| [google-bert-v1](google-bert-v1/) | google-bert/bert-base-uncased | 2171 | 2 | 2e-05 | 128 | 0.985 | 0.865 | 0.913 | 0.864 | 0.888 | 15 of 74 | [danjai/scamlens-qs-google-bert-v1](https://huggingface.co/danjai/scamlens-qs-google-bert-v1) |
| [google-bert-v2](google-bert-v2/) (previous live) | google-bert/bert-base-uncased | 2171 | 4 | 3e-05 | 192 | 0.990 | 0.904 | 0.942 | 0.899 | 0.920 | 11 of 74 | [danjai/scamlens-qs-google-bert-v2](https://huggingface.co/danjai/scamlens-qs-google-bert-v2) |
| [google-bert-v3](google-bert-v3/) | google-bert/bert-base-uncased | 2171 | 3 | 2e-05 | 192 | 0.992 | 0.899 | 0.894 | 0.930 | 0.912 | 7 of 74 | [danjai/scamlens-qs-google-bert-v3](https://huggingface.co/danjai/scamlens-qs-google-bert-v3) |
| [google-bert-v4](google-bert-v4/) | google-bert/bert-base-uncased | 1901 | 3 | 2e-05 | 192 | 0.961 | 0.910 | 0.894 | 0.949 | 0.921 | 5 of 74 | [danjai/scamlens-qs-google-bert-v4](https://huggingface.co/danjai/scamlens-qs-google-bert-v4) |
| [google-bert-v5](google-bert-v5/) | google-bert/bert-base-uncased | 1901 | 3 | 2e-05 | 192 | 0.943 | 0.927 | 0.913 | 0.960 | 0.936 | 4 of 74 | [danjai/scamlens-qs-google-bert-v5](https://huggingface.co/danjai/scamlens-qs-google-bert-v5) |
| [google-bert-v6](google-bert-v6/) | google-bert/bert-base-uncased | 1901 | 3 | 2e-05 | 192 | 0.958 | 0.944 | 0.952 | 0.952 | 0.952 | 5 of 74 | [danjai/scamlens-qs-google-bert-v6](https://huggingface.co/danjai/scamlens-qs-google-bert-v6) |
| [google-bert-v7](google-bert-v7/) (did not train well) | google-bert/bert-base-uncased | 1901 | 2 | 1e-06 | 192 | 0.719 | 0.747 | 0.827 | 0.761 | 0.793 | 27 of 74 | [danjai/scamlens-qs-google-bert-v7](https://huggingface.co/danjai/scamlens-qs-google-bert-v7) |
| [google-bert-v8](google-bert-v8/) **(live)** | google-bert/bert-base-uncased | 1901 | 2 | 3e-05 | 192 | 0.981 | 0.944 | 0.962 | 0.943 | 0.952 | 6 of 74 | [danjai/scamlens-qs-google-bert-v8](https://huggingface.co/danjai/scamlens-qs-google-bert-v8) |
| [google-bert-v9](google-bert-v9/) | google-bert/bert-base-uncased | 1901 | 3 | 3e-05 | 192 | 0.977 | 0.921 | 0.894 | 0.969 | 0.930 | 3 of 74 | [danjai/scamlens-qs-google-bert-v9](https://huggingface.co/danjai/scamlens-qs-google-bert-v9) |
| [google-bert-v10](google-bert-v10/) | google-bert/bert-base-uncased | 1901 | 3 | 3e-05 | 123 | 0.943 | 0.904 | 0.875 | 0.958 | 0.915 | 4 of 74 | [danjai/scamlens-qs-google-bert-v10](https://huggingface.co/danjai/scamlens-qs-google-bert-v10) |
| [google-bert-v11](google-bert-v11/) | google-bert/bert-base-uncased | 1901 | 3 | 4e-05 | 123 | 0.966 | 0.910 | 0.923 | 0.923 | 0.923 | 8 of 74 | [danjai/scamlens-qs-google-bert-v11](https://huggingface.co/danjai/scamlens-qs-google-bert-v11) |
| [google-bert-v12](google-bert-v12/) | google-bert/bert-base-uncased | 1901 | 2 | 4e-05 | 192 | 0.951 | 0.904 | 0.894 | 0.939 | 0.916 | 6 of 74 | [danjai/scamlens-qs-google-bert-v12](https://huggingface.co/danjai/scamlens-qs-google-bert-v12) |
| [google-bert-v13](google-bert-v13/) | google-bert/bert-base-uncased | 1901 | 2 | 3e-05 | 192 | 0.953 | 0.893 | 0.865 | 0.947 | 0.905 | 5 of 74 | [danjai/scamlens-qs-google-bert-v13](https://huggingface.co/danjai/scamlens-qs-google-bert-v13) |
| [updated-tf-idf](updated-tf-idf/) | TF-IDF + logistic regression | 7330 | - | 0.25 | - | 0.963 | 0.854 | 0.779 | 0.964 | 0.862 | 3 of 74 | [danjai/scamlens-qs-updated-tf-idf](https://huggingface.co/danjai/scamlens-qs-updated-tf-idf) |

## Reading the table

- **Test** columns are scored on the 178 hand-written messages in `mcp/data/training/sg_quick_score_test.csv`,
  which are never in the training data. A message counts as a scam at a probability of 0.50 or more.
- **Val F1** is measured on a slice of each run's own training data, so it can't be compared between runs that
  trained on different data. The **Training rows** column shows which runs share a dataset.
- **False positives** are genuine test messages the model called a scam.

## Files for each run

- `params.json`: the settings the run was trained with, and the SHA-256 of its training and test files
- `metrics.json`: training summary (loss, validation F1, how the data was split)
- `eval_compare.json`: test-set scores with 95% confidence intervals and the confusion matrix
- `eval.json`: the probability given to each test message (only for runs scored on the laptop)
- `meta.json`: which data files were used, and the cluster job number
- `hub.json`: where the model was uploaded

## Getting a model

The models are on the Hugging Face Hub (the **Model** column). To download one and make it the live model:

```
.venv/bin/python scripts/quick_score_hub.py pull <run name>
```

It then appears in the web app (**Fine-tune** page, **quick_score** tab). Add `--no-activate` to download
it without changing the live model, or use `pull --all` to download every run (about 6 GB).
See the main [README](../../README.md#getting-the-quick_score-models).
