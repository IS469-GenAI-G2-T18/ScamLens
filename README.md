# ScamLens

An AI-powered anti-phishing investigation system that analyzes suspicious messages using forensic tools, verifies findings with an automated self-correcting reviewer, and outputs an evidence-backed risk verdict.

```
Incoming Message ──► Guardrails ──► Investigator Loop ⇄ MCP Forensic Tools ──► Reviewer ──► Final Verdict
```

## What You Need

- Python 3.10 to 3.12
- A language model, from one of:
  - [Ollama](https://ollama.com) on your laptop (about 16 GB of memory and 9 GB of disk)
  - An SMU Origami account, used on campus or on the SMU VPN

Run every command from the `ScamLens` folder.

## Setup

### 1. Install

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r mcp/requirements.txt
cp .env.example .env
```

On Windows, use `.venv\Scripts\python` wherever this README says `.venv/bin/python`, and `copy` instead of `cp`.

### 2. Turn on the real tools

Open `.env` and remove the `#` from this line:

```env
MCP_SERVER_CMD=python mcp/server.py
```

Without it, the app uses mock tools that return made-up results. With it, links, senders and email headers are checked for real, which can take 15 seconds or more per check.

### 3. Get the quick_score model

`quick_score` is the tool that rates a message's wording. Its fine-tuned BERT model (440 MB) is too big for GitHub, so this command downloads it from the Hugging Face Hub and makes it the live model. You don't need an account.

```bash
.venv/bin/python scripts/quick_score_hub.py pull
```

Without it, `quick_score` quietly uses a smaller, less accurate model. To check, run this. It should print `hf:hf_model`:

```bash
cd mcp && ../.venv/bin/python -c "from scamlens_tools.quick_score import quick_score; print(quick_score('hello')['model'])" && cd ..
```

#### Getting the quick_score Models

The model above, `google-bert-v8`, is the one ScamLens runs with. The 16 other models that were trained and compared are in the [ScamLens quick_score models](https://huggingface.co/collections/danjai/scamlens-quick-score-models-6af289e25ee488d829e83f40) collection. Their settings and scores are in [docs/quick_score_runs/](docs/quick_score_runs/README.md). To try another one, add its name: `.venv/bin/python scripts/quick_score_hub.py pull distilbert-v2`. To download all of them (about 6 GB), run `.venv/bin/python scripts/quick_score_hub.py pull --all`. The web app lists the models you have downloaded on the **Fine-tune** page, **quick_score** tab, where you can also switch between them.

## Run

### 4. Start the app

```bash
.venv/bin/python -m web
```

Open **http://127.0.0.1:8600** in your browser. Leave the terminal open while you use the app.

### 5. Connect a language model

Choose one.

**On your laptop:**

```bash
ollama pull qwen3:14b     # once, about 9 GB
ollama serve              # leave this running in another terminal
```

`.env` is already set up for this. `qwen3:14b` is the same model family and size as the cluster's.

**On the SMU GPU cluster:** open the **Cluster** page and log in with your Origami username and password. Click **Run setup** the first time (20 minutes or more), then **Start server**. When the page says *Serving*, pick the model in the header.

### 6. Investigate

On the **Investigate** page, paste a message or load an example, and click **Investigate**.

### 7. Stop

If you started a cluster server, click **Stop server** on the Cluster page first. The GPU job keeps running after the app closes. Then press `Ctrl+C` in the app's terminal.

## Run From the Command Line

You can investigate a message without the web app. This uses the model in `.env`, which is Ollama unless you changed it. It can't use a cluster server started from the web app.

```bash
# A built-in sample message (s01 to s05 are scams, g01 to g05 are genuine)
.venv/bin/python -m agent --sample s03

# Your own message
.venv/bin/python -m agent "DBS: Your account is locked. Verify at dbs-secure.co" --sender DBS
```

Add `--full` to see complete tool results.

## Saved Results and Traces

The agent comparisons in the report are saved in the repo, so you can view them without rerunning anything or connecting a model.

- `results/comparisons/` has one file per comparison: the settings, the scores and every verdict.
- `traces/compare/` has a trace for every message in those comparisons: each tool call, what the tool returned, the reviewer's check and the final verdict.

To view them, start the app (step 4) and open the **Evaluate** page. Pick one or more saved comparisons and click **Compare** to see their scores side by side. In the example table, click a verdict to see how the agent reached it.

To replay a trace in the terminal, pass its file. Add `--full` to see complete tool results:

```bash
.venv/bin/python scripts/show_trace.py traces/compare/20261108-191141-2fe198/sgb051-20261108-191141-2fe198-c1-r1.jsonl
```

New investigations and comparisons also save files here. Commit only the ones you want to share. To delete old traces from single investigations and smoke tests, run `.venv/bin/python scripts/prune_traces.py`. It never deletes comparison traces.

## Common Problems

| Problem | Cause | Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'fastapi'` | The packages weren't installed into this `.venv`. | Run the install command in step 1 again. |
| `address already in use` | Another program, or another copy of the app, is using port 8600. | Stop the other copy, or run `.venv/bin/python -m web --port 8700`. |
| The page says *The frontend has not been built* | `web/frontend/dist` is missing from your checkout. | Pull again, or build it: `cd web/frontend && npm ci && npm run build` (needs Node). |
| Red dot next to **Model** in the header, or *Could not reach the LLM server* | No model server is running, or `.env` points at the wrong address. | Start the server on the Cluster page, or start Ollama. If you changed `.env`, restart the app. |
| *Could not reach* the cluster | You're off campus, or the address is wrong. | Turn on the SMU VPN and check the login node address. |
| *Login refused* | The cluster rejected the username or password. | Check that `ssh <you>@<login node>` works in a terminal with the same details. Avoid many retries in a row, as clusters can lock an account. |
