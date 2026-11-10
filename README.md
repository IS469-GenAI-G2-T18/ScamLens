# ScamLens: Agent, Reviewer, and Guardrails

An AI-powered anti-phishing investigation system that analyzes suspicious messages using forensic tools, verifies findings with an automated self-correcting reviewer, and outputs an evidence-backed risk verdict.

```
Incoming Message ──► Guardrails ──► Investigator Loop ⇄ MCP Forensic Tools ──► Reviewer ──► Final Verdict
                         │                   │                                     │
                         └───────────────────┴─── Recorded at every step ──────────┴─► traces/<group>/<run_id>.jsonl
```

For integration contracts and inter-member schemas, see [CONTRACTS.md](CONTRACTS.md).

---

## Table of Contents

- [Quick Start](#quick-start)
- [Reference](#reference)
  - [Running Commands](#running-commands)
  - [Tests](#tests)
  - [Model Backends](#model-backends)
    - [Option A: Local LLM via Ollama (Laptop Only)](#option-a-local-llm-via-ollama-laptop-only)
    - [Option B: Remote LLM on SMU GPU Cluster (origami + A40)](#option-b-remote-llm-on-smu-gpu-cluster-origami--a40)
      - [From the Web App (Recommended)](#from-the-web-app-recommended)
      - [By Hand (Phases B.1 to B.5)](#by-hand-phases-b1-to-b5)
    - [Verification: Test LLM Connectivity & Tool Calling](#verification-test-llm-connectivity--tool-calling)
  - [Tool Server: Mock or Real](#tool-server-mock-or-real)
    - [Getting the quick_score Models](#getting-the-quick_score-models)
  - [Web App](#web-app)
  - [Command-Line Tools](#command-line-tools)
  - [Stopping and Cleanup](#stopping-and-cleanup)
- [Starting the App: Common Problems](#starting-the-app-common-problems)
- [Cluster Troubleshooting](#cluster-troubleshooting)
- [Teammate Integration Guide](#teammate-integration-guide)
- [Repository Structure (What's Where)](#repository-structure-whats-where)
- [Key Design Decisions (For Report Reference)](#key-design-decisions-for-report-reference)
- [Known Limitations & Roadmap](#known-limitations--roadmap)
- [Team & Module Ownership](#team--module-ownership)

---

## Quick Start

The shortest way to get the app running. The sections below explain each step in more detail.

**You need:** Python 3.10 to 3.12. For the GPU cluster, you also need an SMU Origami account and to be on campus or on the SMU VPN. To run a model on your laptop instead, you need [Ollama](https://ollama.com).

**1. Install (first time only):**
```bash
cd ScamLens
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r mcp/requirements.txt   # the app, and the real tool server
cp .env.example .env
```
On Windows, use `.venv\Scripts\python` wherever this README says `.venv/bin/python`, and `copy` instead of `cp`. Always run Python commands this way rather than activating the venv ([why](#running-commands)).

The fine-tuned `quick_score` model (BERT, 440 MB) is too big for GitHub. Without it, `quick_score` uses the smaller TF-IDF model in the repo. To get it, see [Getting the quick_score Models](#getting-the-quick_score-models).

**2. Start the app:**
```bash
.venv/bin/python -m web
```
Open **http://127.0.0.1:8600** in your browser. Leave the terminal open while you use the app.

**3. Connect a model.** Choose one:
- **GPU cluster:** on the **Cluster** page, log in with your Origami username and password (or SSH key). Click **Run setup** the first time (about 20 minutes or more), then **Start server**. When the page says *Serving*, pick the model in the header. See [From the Web App](#from-the-web-app-recommended).
- **Your laptop:** run `ollama pull qwen2.5:7b` once, then keep `ollama serve` running in another terminal. `.env` is already set up for this. See [Option A](#option-a-local-llm-via-ollama-laptop-only).

**4. Investigate:** on the **Investigate** page, paste a message or load an example, and click **Investigate**.

**5. Stop:** if you started a cluster server, click **Stop server** on the Cluster page first, because the GPU job keeps running after the app closes. Then press `Ctrl+C` in the app's terminal.

The header shows whether the cluster is connected, whether the server is ready, and which model is selected. If something doesn't start, see [Starting the App: Common Problems](#starting-the-app-common-problems).

---

## Reference

Start with the [Quick Start](#quick-start). These sections explain each part in more detail, and cover what the Quick Start leaves out.

> **Terminal Note:** All commands run from the root `ScamLens` directory on your laptop, **unless explicitly marked as `[CLUSTER]`**.

---

### Running Commands

Run every Python command on your laptop through `.venv/bin/python`, as this README does:

```bash
.venv/bin/python -m web                 # the web app
.venv/bin/python -m pytest              # the tests
.venv/bin/python -m agent --sample s01  # the command-line agent
```

This keeps working if the project folder is moved or renamed. `source .venv/bin/activate` and the scripts in `.venv/bin` (such as `pytest`) store the folder's old location, so after a move they quietly run a different Python, or fail with `bad interpreter`. On Windows, use `.venv\Scripts\python` instead.

`requirements.txt` installs the agent, the web app and the cluster client. `mcp/requirements.txt` installs the real tool server. The Quick Start installs both.

---

### Tests

The agent tests use a scripted fake LLM (`tests/fake_llm.py`), and the tool tests use a recorded lookup snapshot and a fake network, so no GPU or internet is needed.

```bash
# Agent, guardrail, reviewer, cluster and web app tests (128 tests)
.venv/bin/python -m pytest -v

# MCP tool tests, including search_advisories and quick_score (76 tests)
cd mcp && ../.venv/bin/python -m pytest && cd ..
```

All tests should pass (204 in total). Run them after making any code change.

---

### Model Backends

ScamLens requires an OpenAI-compatible LLM endpoint that supports structured tool calling (function calling).

> [!IMPORTANT]
> **CRITICAL: Choose EITHER Option A OR Option B below. Do NOT execute commands from both options!**
>
> | Backend | Where it Runs | Model | Best For | Hardware Needed |
> | :--- | :--- | :--- | :--- | :--- |
> | **Option A (Local)** | Local laptop | `Qwen2.5-7B` | Quick development, testing logic, UI trials | Modern laptop (CPU/GPU) |
> | **Option B (Cluster)** | SMU GPU Cluster | `Qwen3-14B` | Official evaluation, benchmark scoring, final report | SMU Origami account + NVIDIA A40 |

```
                ┌────────────────────────────────────────────────────────┐
                │            WHICH LLM BACKEND DO YOU NEED?             │
                └───────────────────────────┬────────────────────────────┘
                                            │
                    ┌───────────────────────┴───────────────────────┐
                    ▼                                               ▼
         [Option A: Local Ollama]                      [Option B: SMU GPU Cluster]
       - Runs on your laptop                         - Runs on origami A40 node
       - Fast setup, zero cluster queue              - High quality, full 14B model
       - Ideal for dev & debugging                   - Mandatory for evaluation results
                    │                                               │
                    ▼                                               ▼
           Go to Option A steps                            Go to Option B steps
```

---

#### Option A: Local LLM via Ollama (Laptop Only)

*Use this option for local development, rapid prototyping, and quick debugging on your laptop.*

1. **Download the model weights (one-time):**
   ```bash
   ollama pull qwen2.5:7b     # ~4.7 GB download
   ```

2. **Start the local Ollama server:**
   ```bash
   ollama serve
   ```
   *Leave this terminal window open in the background. Open a new terminal to run ScamLens.*

3. **Verify `.env` configuration:**
   The `.env.example` file is already pre-configured for Option A by default:
   ```env
   # Option A: local Ollama on your laptop
   LLM_BASE_URL=http://localhost:11434/v1
   LLM_API_KEY=ollama
   LLM_MODEL=qwen2.5:7b
   LLM_TIMEOUT_S=400
   ```

---

#### Option B: Remote LLM on SMU GPU Cluster (origami + A40)

*Use this option for official evaluations and benchmark scoring using `Qwen/Qwen3-14B`.*

You can run the cluster server from the web app (recommended) or by hand. You only need one of the two.

##### From the Web App (Recommended)
The web app does Phases B.1 to B.5 for you over SSH, and can also fine-tune the base model. Start it first ([Quick Start](#quick-start), step 2), then use its **Cluster** page. You don't need to edit `.env` or open a tunnel yourself.

1. **Connect:** enter the login node address, your username, and your password or SSH key. Passwords are only used to log in and are not saved. The first time, the app shows the cluster's key fingerprint; trust it only if it matches the one your cluster admin publishes.
2. **Set up (first time only):** click **Run setup**. It installs vLLM and the training packages into `~/venvs`, downloads the base model, and creates `~/.vllm_key`. It takes 20 minutes or more and keeps going if you close the page.
   - **Gated models** such as `meta-llama/Llama-3.1-8B-Instruct` need a Hugging Face account that has accepted the model's license on its Hugging Face page (approval can take a while). Create a token with Read access at huggingface.co/settings/tokens and paste it into **Hugging Face token** before running setup. It is sent over SFTP and saved on the cluster as `~/scratch/hf/token` (readable only by you), and never stored by the web app. Leave the field empty to keep the token already saved. To do it by hand instead, run `HF_HOME=~/scratch/hf ~/venvs/finetune/bin/hf auth login` on the login node.
3. **Serve:** click **Start server**. The tool-call parser and other vLLM settings follow the model family (`serve_profile` in `cluster/client.py`): Qwen uses `hermes`, Mistral uses `mistral` with Mistral's own file format, Llama 3.1 to 3.3 use `llama3_json`, Qwen3.5 models use `qwen3_coder` with thinking off, and hybrid Qwen3 models such as `Qwen/Qwen3-14B` run with thinking off. The job waits for a GPU, then takes a few minutes to load the model. The app opens the tunnel itself, so stop any manual tunnel on the same local port. Use **Test tool calling** to check the model before relying on it.
4. **Switch:** pick the model in the header. Each investigation uses the selected model, and the trace records which one.
5. **Fine-tune (optional):** on the **Fine-tune** page, upload a `.jsonl` or `.csv` file, pick a preset or adjust the settings, and start training. Results go to `~/scratch/scamlens`. To serve a finished model, tick it on the Cluster page and click **Restart server with this list**.
6. **Free disk space (optional):** **Downloaded models** on the Cluster page lists the base models in `~/scratch/hf/hub` with their size. Click **Delete** to remove one you no longer need. Deletion is refused while setup is running or while the server or a training run uses the model. To switch models, delete the old one, then enter the new one in **Set up** and run setup again.

Dataset formats, one example per line:
```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "...", "tool_calls": [...]}], "tools": [...]}
{"text": "Your account is locked...", "label": "scam"}
```
Labelled rows only teach scam-or-genuine classification, not how to investigate with tools, so use **Test tool calling** on the Cluster page before relying on a fine-tuned model in the agent. For the S1 to S4 comparison, every system must use the same model.

##### By Hand (Phases B.1 to B.5)
Use this if you want to manage the job yourself, for example to use the [command-line tools](#command-line-tools) without the web app. If the web app is running, restart it after editing `.env` in Phase B.5.

##### Phase B.1: One-Time Setup `[CLUSTER]`
Log in to the SMU origami cluster (`ssh <you>@<origami address>`) and execute:

```bash
# 1. Load compatible Python 3.12 (system default is 3.9, which vLLM does not support)
module load Python/3.12.8-GCCcore-13.3.0

# 2. Create and activate a dedicated vLLM virtual environment
python3 -m venv ~/venvs/vllm
source ~/venvs/vllm/bin/activate
pip install --upgrade pip && pip install vllm      # Takes ~10 minutes

# 3. Pre-download model weights to scratch storage (~30 GB)
# Note: Cluster compute nodes are offline; weights must be downloaded on login node first.
export HF_HOME=~/scratch/hf && mkdir -p $HF_HOME
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-14B')"

# 4. Generate an authentication key to protect your endpoint
openssl rand -hex 16 > ~/.vllm_key
cat ~/.vllm_key    # Copy this token string (you will put it into your laptop's .env)
```

##### Phase B.2: Copy Job Script to Cluster `[LAPTOP]`
From your laptop terminal, transfer the SLURM submission script:
```bash
scp cluster/serve_llm.sbatch <you>@<origami address>:~/
```

##### Phase B.3: Launch the vLLM Server Job `[CLUSTER]`
In each session where you need the cluster LLM, log in to `origami` and run:

```bash
# 1. Export authentication key and submit the SLURM batch job
export VLLM_API_KEY=$(cat ~/.vllm_key)
sbatch serve_llm.sbatch                # Output: Submitted batch job <JOBID>

# 2. Check queue status and note the assigned compute node
squeue -u $USER                        # PD = waiting in queue, R = running
# Look at the NODELIST column (e.g., avenue, lucas, etc.)

# 3. Follow the log until the server is ready
tail -F vllm-<JOBID>.log               # Wait until "Application startup complete" appears
# Press Ctrl+C once ready (the vLLM server will continue running in the background)
```

##### Phase B.4: Create SSH Tunnel `[LAPTOP]`
Open a dedicated terminal on your laptop and forward traffic to the compute node. GPU nodes are shared, so the job
picks a free port on its node instead of a fixed one. Find it in the first line of the log:

```bash
grep '^Node: ' vllm-<JOBID>.log | tail -n 1     # e.g. "Node: avenue  Model: Qwen/Qwen3-14B  Port: 41234"
```

The log also prints the ready-made tunnel command. Run it on your laptop:

```bash
# Replace <NODELIST> and <PORT> with the values from that line, and <you>@<origami address> with your credentials
ssh -N -L 8000:<NODELIST>:<PORT> <you>@<origami address>
```
*Keep this terminal open.* It produces no output while working, maintaining the secure bridge to `localhost:8000` on your laptop.

##### Phase B.5: Update Local `.env` Configuration `[LAPTOP]`
In your laptop's `.env` file:
1. Comment out the Option A block with `#`.
2. Uncomment the Option B block and paste your cluster key:
```env
# Option B: SMU GPU cluster via SSH tunnel
LLM_BASE_URL=http://localhost:8000/v1
LLM_API_KEY=<PASTE_VALUE_FROM_~/.vllm_key>
LLM_MODEL=Qwen/Qwen3-14B
LLM_TIMEOUT_S=120
# Qwen3-14B thinks by default; this turns it off. Drop it for non-Qwen3 models:
LLM_CHAT_TEMPLATE_KWARGS={"enable_thinking": false}
```
For a model family other than Qwen, also change `--tool-call-parser hermes` when you start vLLM, for example to `mistral`. The web app picks the parser for you.

---

#### Verification: Test LLM Connectivity & Tool Calling

Regardless of whether you chose **Option A** or **Option B**, run this connectivity check on your laptop:

```bash
.venv/bin/python scripts/check_llm.py
```

This script verifies three essential capabilities:
1. **Reachable:** Connects to `LLM_BASE_URL` and lists available models.
2. **Chat works:** Performs basic text generation.
3. **Tool calling works:** Validates structured function calling (`hermes` tool call parser).

All 3 checks must pass before proceeding to investigations.

If you serve the model from the web app, `check_llm.py` doesn't apply, because it reads `.env` and the app keeps its tunnel to itself. Use **Test tool calling** on the Cluster page instead.

---

### Tool Server: Mock or Real

By default, the agent uses internal **mock tools** (`mock_tools/`). These return simulated forensic data instantly without requiring an internet connection.

To connect the real MCP tool server, update `.env` and restart the web app:

```env
# Point agent to the real MCP tool server
MCP_SERVER_CMD=python mcp/server.py
```
Leave `python` as it is: the agent replaces it with the Python that is running ScamLens, so the server gets the `.venv` packages.

The real server offers 7 tools:

| Tool | What it checks |
| :--- | :--- |
| `check_link` | Short-link redirects, official or look-alike domain, domain age (RDAP), mail server, first HTTPS certificate, known-bad link lists |
| `check_sender` | SMS sender IDs, phone numbers (country, mobile vs. hotline), email display-name mismatches |
| `check_email_headers` | SPF, DKIM and DMARC results, Reply-To and Return-Path domains |
| `check_qr` | QR codes in an image; links are checked like `check_link`, SGQR/PayNow codes are unpacked |
| `check_conversation` | Warning signs across a whole chat, the line where each first appears, and the scam pattern they match |
| `search_advisories` | Hybrid search (MiniLM embeddings + TF-IDF, merged by reciprocal rank fusion) over 14 official scam advisories in `mcp/data/advisories.csv` |
| `quick_score` | Wording-only scam probability from a fine-tuned BERT model ([download it](#getting-the-quick_score-models)). Without the download it uses the TF-IDF + logistic regression model in `mcp/data/quick_score/linear_model.json` |

> [!NOTE]
> `search_advisories` downloads the `all-MiniLM-L6-v2` embedding model on first use, and the server loads it in the background at start-up. Without `sentence-transformers` it falls back to keyword search and says so in its result. Settings: `SCAMLENS_ADVISORY_SEARCH` (`hybrid`, `embedding` or `keyword`) and `SCAMLENS_QUICK_SCORE_MODEL` (`builtin`, a path to a `linear_model.json`, or a HuggingFace model). See [mcp/README.md](mcp/README.md).

#### Getting the quick_score Models

The model ScamLens runs with is `google-bert-v8`, a fine-tuned `bert-base-uncased`. It and the 16 other models that were trained and compared are on the Hugging Face Hub, because they are too big for GitHub:

- **All models:** [ScamLens quick_score models](https://huggingface.co/collections/danjai/scamlens-quick-score-models-6af289e25ee488d829e83f40)
- **Settings and scores for every run:** [docs/quick_score_runs/](docs/quick_score_runs/README.md)

The models are public, so you don't need a Hugging Face account. To use the live model, do one of these, then restart the web app:

```bash
# Option 1 (recommended): download it to where ScamLens looks for it
.venv/bin/hf download danjai/scamlens-qs-google-bert-v8 --local-dir mcp/data/quick_score/hf_model
```

```env
# Option 2: name it in .env. It downloads the first time quick_score runs.
SCAMLENS_QUICK_SCORE_MODEL=danjai/scamlens-qs-google-bert-v8
```

To check which model is in use, look at the `model` field of a `quick_score` result: `hf:hf_model` (option 1) or `hf:scamlens-qs-google-bert-v8` (option 2) is the BERT model, and `tfidf-logreg-scamlens` is the TF-IDF model.

Option 2 overrides the model chosen on the web app's quick_score page, so use option 1 if you train or switch models there. To try another run, use its name from the collection in either option. To see a run on the web app's quick_score page, download it to `mcp/data/quick_score/candidates/<run name>/`.

After training a new model, `python scripts/quick_score_hub.py export` saves its record in `docs/quick_score_runs/`, and `python scripts/quick_score_hub.py push` uploads it. Run `export` before downloading the model from the cluster.

#### Forensic Lookup Modes (`SCAMLENS_LOOKUP_MODE` in `.env`)

| Mode | Purpose | Description |
| :--- | :--- | :--- |
| `live` *(default)* | Interactive trials & demo | Queries real-time APIs (Google Safe Browsing, URLhaus, WHOIS, DNS). Lookups can take 15+ seconds. |
| `record` | Test set snapshot creation | Runs live lookups once across the test set and serializes responses to `mcp/data/lookup_snapshot.json`. |
| `replay` | Evaluation benchmarks | Reads lookups exclusively from the saved snapshot. Eliminates network variance for 100% reproducible results. |

> [!NOTE]
> Live lookups for unknown domains can take 15+ seconds. The agent allows up to 45 seconds per tool call by default (configured via `TOOL_TIMEOUT_S` in `.env`).

---

### Web App

Start it as in the [Quick Start](#quick-start). It needs only Python, because the built frontend is committed in `web/frontend/dist`. If port 8600 is taken, run `.venv/bin/python -m web --port 8700`. The app only answers at `127.0.0.1` or `localhost`, and reads `.env` once at start-up, so restart it after changing that file.

| Page | What it does |
| :--- | :--- |
| **Investigate** | Paste a message or load an example, choose S3 or S4, the reviewer, guardrails, model and disabled tools. Each check appears live, followed by the verdict with its cited evidence. |
| **Cluster** | Log in, run the one-time setup, start and stop the LLM server, choose adapters, and test tool calling. |
| **Fine-tune** | Check a dataset, set every training, LoRA and run parameter (or start from a preset), and watch loss, learning rate and gradient norm update live. Tick runs to overlay their curves and compare their settings. |
| **Evaluate** | Score a fine-tuned model: quick classification with the adapter on and off, and full agent comparisons across models and systems. |

The header always shows the cluster connection, server state and selected model. The cluster login and tunnel survive a browser reload, and end when the server stops.

**Security:** the server holds a live cluster login and has no user accounts. It only binds to `127.0.0.1` and refuses requests with an unexpected Host or Origin, so other machines and other websites in your browser can't call it. Don't put it behind a proxy or expose its port. Passwords are used once to log in and are never stored, logged or returned.

**Reading the evaluation:**
- Every chart shows its sample size, and rates show 95% Wilson intervals. Overlapping intervals mean a difference may be chance. Repeating a message shows run-to-run variation, but doesn't narrow the interval.
- The app warns when a test set has under 30 messages (`data/sample_messages.jsonl` has 10) or overlaps the model's training data. Use a larger test set that the model hasn't seen before quoting numbers.
- Unsure counts as not scam for scam metrics (`CONTRACTS.md`). A run that crashed has no verdict, so it is counted separately and left out of the scores.
- Quick classification tests classification only, and is not available for chat-format data, which has no labels to score. An unreadable reply counts as not scam and is never correct. It scores up to 200 rows.
- Each comparison shows its tool mode. Live lookups can change between runs, so use replay mode (it needs `mcp/data/lookup_snapshot.json`) for numbers you will compare later.
- Comparisons are saved in `results/comparisons/` after each message, so a cancelled or interrupted one keeps what finished.

**Changing the frontend:** this needs Node. Run `npm ci` and then `npm run dev` in `web/frontend`, with the Python server running, and open the address it prints. Run `npm run build` and commit `web/frontend/dist` when you finish.

---

### Command-Line Tools

Everything the web app does for a single message also works from the terminal, with the model and tools set in `.env`. These tools also run batch smoke tests and replay traces.

#### 1. Investigate Custom Messages via CLI

```bash
# Investigate an SMS message with a custom sender tag
.venv/bin/python -m agent "DBS: Your account is locked. Verify at dbs-secure.co" --sender DBS

# Investigate a phishing email with full sender address
.venv/bin/python -m agent "Confirm your login at https://bit.ly/x" --channel email --sender "DBS <a@dbs-alerts.test>"

# Show full untruncated model thoughts and tool payloads
.venv/bin/python -m agent "DBS: Your account is locked. Verify at dbs-secure.co" --sender DBS --full
```

#### 2. Investigate Pre-Packaged Benchmark Samples
Built-in samples are defined in `data/sample_messages.jsonl` (`s01`–`s05` are scam cases; `g01`–`g05` are genuine cases):

```bash
# Run investigation on sample scam message s03 (default: System S4 full pipeline)
.venv/bin/python -m agent --sample s03

# Run ablation: System S3 (bare agent without guardrails or reviewer self-correction)
.venv/bin/python -m agent --sample s03 --system S3
```

#### 3. Run Batch Smoke Tests

```bash
# Run all 10 sample messages, displaying a one-line summary per message
.venv/bin/python scripts/smoke_test.py

# Run specific samples with verbose live step-by-step trace output
.venv/bin/python scripts/smoke_test.py -v --only s01,g05
```

#### 4. Replay and Inspect Traces

Every investigation generates a structured audit log in `traces/<group>/<run_id>.jsonl`. The group is `investigate/` for single runs, `compare/<comparison id>/` for the Compare page and `smoke/<system>-<tag>/` for smoke tests.

```bash
# Replay the most recent investigation trace in your terminal
.venv/bin/python scripts/show_trace.py --latest

# Replay a specific trace file with full untruncated content
# (smoke-test traces are named <message id>-<system>-smoke-<HHMMSS>.jsonl)
.venv/bin/python scripts/show_trace.py traces/smoke/S4-smoke-143012/s01-S4-smoke-143012.jsonl --full

# Delete investigate/ and smoke/ traces older than 14 days (--dry-run lists them first).
# Comparison traces in compare/ are never deleted, because the Compare page opens them.
.venv/bin/python scripts/prune_traces.py --dry-run
```

#### 5. Evaluate the Advisory Search and Retrain the Classifier

```bash
# Hit@1, hit@3 and MRR for search_advisories on mcp/data/advisory_eval.csv
cd mcp && ../.venv/bin/python eval_advisories.py && cd ..

# Rebuild quick_score's train/test files, then retrain (overwrites linear_model.json; add --output <path> to save elsewhere)
# See mcp/data/training/README.md for what each data file is
.venv/bin/python scripts/prepare_quick_score_data.py
.venv/bin/python scripts/train_quick_score.py --sg-weight 5
`

#### 6. Run Automated Evaluation Suite (Member 4)

ScamLens implements an end-to-end evaluation harness strictly adhering to the hierarchy:
**Programmatic Checks → Verifiable Rewards → LLM-as-a-Judge → Human Evaluation** (no surface n-gram overlap metrics like BLEU or ROUGE are used for generative reasoning).

##### Evaluation Modules:
1. **Programmatic Checks & Verifiable Verification**: Deterministic validation of `submit_verdict` JSON schema adherence, Layer 1 deterministic citation verification (identifying phantom/hallucinated tags), and held-out 3-class classification metrics (`Safe`, `Suspicious`, `Malicious`).
2. **Trajectory & Agentic Evaluation Scorecard**: End-to-end task success, tool-call accuracy (selection precision/recall, MCP schema validity, error recovery), step efficiency (6-step budget, loop & cycle detection), token cost & wall-clock latency, and output stability robustness under phrasing/formatting perturbations.
3. **RAG Retrieval & Generation Metrics**: Evaluation of retriever and generator (`search_advisories`): Precision, Recall, and F1 against ground-truth source documents, claim faithfulness / groundedness, context & answer relevance, and retrieval trajectory loop detection.
4. **LLM-as-a-Judge Protocol with Bias Controls**: Model-based judge for open-ended quality dimensions (**Helpfulness**, **Tone**, and **Reasoning Coherence**) using explicit 1–5 rubrics and mandatory justifications, position-swap bias control ($A \leftrightarrow B$ consistency check), and cross-family self-preference mitigation.
5. **Baseline Comparison Suite (Ablation Study)**: Cross-system benchmarks across **S1 (Zero-Shot)**, **S2 (Sequential)**, **S3 (Bare Agent)**, and **S4 (Full Pipeline)**, aggregating results into a unified summary table reporting: `Task Success (F1)`, `Tool Accuracy`, `Step Efficiency`, `Hallucinated Citations (%)`, `Average Tokens`, and `Latency`.

```bash
# Evaluate System S4 on the benchmark dataset with scorecard metrics
.venv/bin/python scripts/evaluate_agent.py --file data/sample_messages.jsonl --system S4

# Run evaluation with cross-family LLM-as-a-Judge protocol (Helpfulness, Tone, Coherence)
.venv/bin/python scripts/evaluate_agent.py --system S4 --run-judge

# Run ablation comparison on System S3 (bare agent without guardrails/reviewer)
.venv/bin/python scripts/evaluate_agent.py --system S3 --output results/eval_S3.json

# Run multi-repeat consistency & robustness check (3 runs per message)
.venv/bin/python scripts/evaluate_agent.py --repeats 3 --system S4

# Run side-by-side comparative evaluation and generate unified ablation summary table
.venv/bin/python scripts/compare_systems.py --systems S1,S2,S3,S4 --output results/comparison.md
```

---

### Stopping and Cleanup

**If you used the web app:** see [Quick Start](#quick-start), step 5. Stopping the app ends the cluster login and tunnel, but a server or training job keeps running, and using GPU quota, until you stop it on the Cluster or Fine-tune page.

#### If you used Option A (Ollama):
- Press `Ctrl+C` in the `ollama serve` terminal window, or quit the Ollama desktop app.

#### If you used Option B by hand:
```bash
# 1. On your laptop:
# Stop the SSH tunnel by pressing Ctrl+C in its terminal window.

# 2. On the origami cluster login node:
# Cancel your running GPU job so it does not waste compute quota
squeue -u $USER            # Find your active <JOBID>
scancel <JOBID>            # Stop the SLURM job
exit                       # Disconnect from cluster
```

---

## Starting the App: Common Problems

| Problem | Cause | Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: No module named 'fastapi'` | The packages weren't installed into this `.venv`. | Run `.venv/bin/python -m pip install -r requirements.txt`. |
| `bad interpreter` or `No such file or directory` when running a `.venv/bin` script | The project folder moved after the venv was created. | Use `.venv/bin/python -m web` (and `.venv/bin/python -m pytest`), or recreate the venv. |
| `address already in use` | Another program, or another copy of the app, is using port 8600. | Stop the other copy, or run `.venv/bin/python -m web --port 8700`. |
| The page says *The frontend has not been built* | `web/frontend/dist` is missing from your checkout. | Pull again, or build it: `cd web/frontend && npm ci && npm run build` (needs Node). |
| *Unexpected Host header* or *Requests from other websites are not allowed* | The page was opened through another address, such as the laptop's network IP. | Open `http://127.0.0.1:8600` on the same laptop. |
| Red dot next to **Model** in the header, or *Could not reach the LLM server* | No model server is running, or `.env` points at the wrong address. | Start the server on the Cluster page, or start Ollama. If you changed `.env`, restart the app. |
| *Could not reach* the cluster | You're off campus, or the address is wrong. | Turn on the SMU VPN and check the login node address. |
| *Login refused* | The cluster rejected the username or password. | Check that `ssh <you>@<login node>` works in a terminal with the same details. Avoid many retries in a row, as clusters can lock an account. |
| *Local port 8000 is busy* | A manual SSH tunnel or another program uses that port. | Stop the manual tunnel, or choose another **Local port** on the Cluster page. The app remembers the port you choose. |
| Model stays on *loading*, and **Test tool calling** says *Error code: 401* | The tunnel reaches a different vLLM server, not yours. A server job started before the app chose free ports always used port 8000, which another user on the same node may also use. | Stop and start the server on the Cluster page. New jobs pick a free port and the tunnel follows it. |

---

## Cluster Troubleshooting

| Issue / Error Message | Root Cause | Solution |
| :--- | :--- | :--- |
| `sbatch: error: QOSMaxCpuPerJobLimit` | Too many CPUs requested for your QoS tier. | The batch script asks for 4 CPUs (`--cpus-per-task=4`). Check your account limits with `sacctmgr show qos format=name%20,maxtrespu%40,maxtres%40 -p`. |
| Log shows `python3.9` or `unsupported operand type(s) for \|` | The venv was built using the cluster's default Python 3.9. | Rebuild the venv using Python 3.12: `module load Python/3.12.8-GCCcore-13.3.0 && python3 -m venv ~/venvs/vllm`. |
| `libpython3.11.so... cannot open shared object file` | The venv was built with a Python module different from the currently loaded module. | Re-load the matching module or rebuild your `~/venvs/vllm` virtual environment. |
| `RuntimeError: Could not find nvcc` | Cluster GPU nodes do not provide the CUDA compiler `nvcc`. | Ensure `export VLLM_USE_FLASHINFER_SAMPLER=0` is set in the batch script (already included in `serve_llm.sbatch`). |
| Job stays in `PD (Priority)` or `PD (Resources)` | Compute nodes are busy waiting for an A40 GPU. | Wait for allocation, request a shorter duration (`--time=02:00:00`), or change `--gres=gpu:a40:1` to `--gres=gpu:l40s:1`. |
| `--gres=gpu:1` allocates a GTX 1080 Ti | Generic GPU requests pick the oldest available card. | Always specify the GPU model explicitly: `--gres=gpu:a40:1` or `--gres=gpu:l40s:1`. |
| `check_llm.py` fails to connect | The SSH tunnel dropped or the job was pre-empted onto another node. | Run `squeue -u $USER`. If the job moved to a new node, restart your laptop's SSH tunnel pointing to the new `NODELIST`. |
| `vllm-<JOBID>.log: No such file` | The job hasn't started writing output yet. | Ensure you replaced `<JOBID>` with the actual numeric ID from `sbatch`. `tail -F` will wait until the file is created. |
| Process terminates when logging out of cluster | Session was killed by terminal disconnect. | Run long-running tasks inside a tmux session: `tmux new -s setup`, detach with `Ctrl+B` then `D`, reattach with `tmux attach -t setup`. |

---

## Teammate Integration Guide

### Member 4 (Evaluation Lead) – Calling the Agent from Python

To run batches programmatically during evaluation:

```python
from agent import preset, run_batch

# Run batch evaluation with System S4 (optionally disable specific tools for ablation)
results = run_batch(
    messages,
    preset("S4", disabled_tools=["search_advisories"]),
    tag="r1"
)
```

> [!IMPORTANT]
> Always set `SCAMLENS_LOOKUP_MODE=replay` in `.env` during evaluation runs to guarantee reproducible results from snapshot data.

### Tool Development via Claude Code

To use the tools directly from Claude Code, create a `.mcp.json` file in the project root (it is not committed):

```json
{
  "mcpServers": {
    "scamlens": {
      "command": ".venv/bin/python",
      "args": ["mcp/server.py"]
    }
  }
}
```

When you open the project in Claude Code (VS Code or terminal), approve the server prompt and inspect tool availability with `/mcp`.

---

## Repository Structure (What's Where)

| File / Directory | Module Role | Functionality |
| :--- | :--- | :--- |
| `agent/guardrails.py` | Guardrails Pipeline | Strips zero-width/invisible characters, masks PII, normalizes confusables, extracts indicators, detects prompt injection |
| `agent/investigator.py` | Core Agent Loop | ReAct-style LLM reasoning loop: Thought → Tool Call → Observation → Repeat → `submit_verdict` (enforces 6-tool budget) |
| `agent/reviewer.py` | Reviewer Critic | **Layer 1:** Deterministic citation audit. **Layer 2:** LLM verification of claims against cited evidence |
| `agent/run.py` | Execution Entrypoints | `run_scamlens()` (single message) and `run_batch()` (evaluation batches) |
| `agent/config.py` | Configuration & Presets | Knobs, timeouts, system presets (`S3` bare agent, `S4` full pipeline), ablation flags |
| `agent/prompts.py` | Prompt Templates | System instructions, investigator prompts, reviewer critic prompts |
| `agent/tools_client.py` | MCP Client | Starts the MCP tool server as a subprocess (stdio), lists its tools, and executes tool calls; errors come back as `{"ok": false}` |
| `agent/llm.py` | LLM Gateway | Thin async wrapper around the OpenAI client; works with vLLM, Ollama or a hosted API, with the timeout from `LLM_TIMEOUT_S` |
| `mock_tools/server.py` | Mock Tool Server | Fast, deterministic stand-in with the same tool names and output fields; used when `MCP_SERVER_CMD` is not set |
| `mcp/server.py` | Real MCP Tool Server | Publishes the 7 tools: `check_link`, `check_sender`, `check_email_headers`, `check_qr`, `check_conversation`, `search_advisories`, `quick_score` |
| `mcp/scamlens_tools/` | Tool Implementations | Link, sender, email, QR and conversation checkers, lookups (live / record / replay), `advisories.py` (advisory search), `quick_score.py` (classifier) |
| `mcp/data/` | Reference & Model Data | Official brand domains and contacts, `advisories.csv` (14 advisories), `advisory_eval.csv`, quick_score training data (`training/`, see its README), `quick_score/linear_model.json` |
| `mcp/eval_advisories.py` | Evaluation Utility | Measures advisory search hit@1, hit@3, MRR and false strong matches for each search method |
| `mcp/tests/` | Tool Tests | 76 offline tests for the tools, advisory search, classifier, and contract compatibility with the mock |
| `web/` | Web App Backend | FastAPI server (`.venv/bin/python -m web`): investigations, cluster control, fine-tuning streams and comparisons, on localhost only |
| `web/comparison.py` | Evaluation | Comparison runner, scam metrics and Wilson intervals |
| `web/frontend/` | Web App Frontend | React + Vite + Recharts source; the built files in `dist/` are committed |
| `agent/present.py` | Shared Display Code | Examples, readable tool results and the tool-calling test, used by the web app |
| `cluster/serve_llm.sbatch` | Cluster Job Script | SLURM batch script for running vLLM on an A40 GPU on SMU Origami, optionally with fine-tuned LoRA adapters |
| `cluster/client.py` | Cluster Client | SSH logins, uploads, Slurm jobs, and the tunnel to the LLM server |
| `cluster/dataset.py` | Dataset Check | Validates uploaded training data and converts it to chat format |
| `cluster/finetune.py`, `cluster/finetune.sbatch` | Fine-Tuning Job | QLoRA training that produces a LoRA adapter and writes `metrics.jsonl` and `eval.json`; resumes after pre-emption |
| `cluster/setup_finetune.sh` | Cluster Setup | One-time install and model download on the login node |
| `docs/model_choice.pdf` | Documentation | Empirical benchmark and rationale for choosing Qwen2.5-14B-Instruct |
| `docs/diagrams/` | Documentation | Architecture diagrams (simple and detailed), as Mermaid/PlantUML sources and PNGs |
| `scripts/check_llm.py` | Diagnostic Utility | Pre-flight verification script for LLM connectivity and tool calling capability |
| `scripts/smoke_test.py` | Diagnostic Utility | Fast verification test across 10 benchmark messages with live console metrics |
| `scripts/show_trace.py` | Trace Inspector | CLI utility to replay and inspect detailed execution traces |
| `scripts/prune_traces.py` | Trace Cleanup | Deletes old single-run and smoke-test traces; never touches comparison traces |
| `scripts/train_quick_score.py` | Training Script | Trains and evaluates the `quick_score` classifier (TF-IDF + logistic regression, or optional DistilBERT fine-tuning) |
| `tests/` | Unit Tests | 128 automated test cases covering guardrails, investigator loop, reviewer logic, fallbacks, cluster client, fine-tuning helpers and the web API |

---

## Key Design Decisions (For Report Reference)

| Design Decision | Justification & Empirical Motivation |
| :--- | :--- |
| **Verdict via `submit_verdict` Tool** | Open-source instruction-tuned models follow structured JSON schemas far more reliably via tool/function calls than free-form Markdown/JSON generation. |
| **Short Evidence IDs (`T1`, `H1`)** | Short alphanumeric IDs assigned by the harness prevent LLM citation hallucinations. Models copy short tokens reliably, whereas long UUIDs or URLs get corrupted. |
| **Clue Extraction Before Normalization** | Cyrillic look-alike homoglyphs (e.g. `dbs-sеcurе.com`) are high-risk indicators. Normalizing them beforehand destroys forensic evidence. Clues are recorded raw, then normalized for readability. |
| **Harness Findings as Citable Evidence (`H1`)** | Synthetic attacks like hidden prompt injections do not generate external tool calls. Tagging harness observations as citable evidence allows the investigator and reviewer to reference them directly. |
| **Prompt Injections Treated as Threat Indicators** | Legitimate institutional senders never embed adversarial LLM instructions. A detected prompt injection is treated as decisive evidence of scam intent rather than silently suppressed. |
| **Forced Verdict on Budget Exhaustion** | When the 6-tool budget is exhausted or step limit is reached, all other tools are stripped and only `submit_verdict` is provided, preventing infinite query loops. |
| **Graceful Verdict Parsing Fallbacks** | If an LLM emits a verdict in free-form response text instead of invoking `submit_verdict`, regex/JSON parsers extract the verdict and record the deviation in `verdict_via` for metrics reporting. |
| **Reviewer Evaluates Findings Individually** | Testing revealed that asking an LLM reviewer to "list all issues" resulted in hallucinated nitpicks. Asking whether each finding is individually supported yielded significantly higher calibration. |
| **"Could Not Check" Treated as an Evidence Gap** | Distinguishes between verified negative evidence and missing data. E.g., an unlisted hotline number should be noted as an unverified gap rather than flagged as an active scam indicator. |
| **Deterministic Layer-1 Reviewer** | Fast regex/set validation ensures every cited evidence ID exists in the trace. Bypasses unnecessary and expensive LLM reviewer calls when citations are malformed. |
| **Single Reviewer Critique Round** | The reviewer critiques the draft once. If unsupported claims persist after retry, they are dropped from the final output, guaranteeing that no unverified claims reach the user. |
| **Shared 6-Call Budget Across Retries** | Self-correction retries share the original tool invocation budget, keeping total inference cost and latency bounded. |
| **Cached Re-Query of Tool Observations** | When self-correcting after review, models frequently re-request the same tool checks. ScamLens returns previous observations with matching evidence IDs at zero cost. |
| **Ablation via Tool Pruning** | Disabled tools in ablation experiments are completely removed from the schema rather than mocked to fail, ensuring clean baseline comparisons. |
| **Errors Returned as Forensic Observations** | Tool execution failures return structured `{"ok": false, "error": "..."}` objects rather than raising Python exceptions, allowing the investigator to reason over failed queries. |
| **Explicit Interpreter Binding** | `MCP_SERVER_CMD=python ...` dynamically resolves `sys.executable` to guarantee the subprocess uses the active virtual environment's packages. |
| **Hybrid Advisory Search** | Embeddings match paraphrases ("parcel stuck" ≈ "redelivery fee") while TF-IDF matches exact names (DBS, Telegram). Reciprocal rank fusion merges the two rankings without having to compare their score scales. |
| **Genuine Look-Alikes in the Advisory Index** | Genuine bank and delivery messages are about the same topics as the scams. If a message is closer to a genuine example than to the scam examples, a strong match is capped at weak and the agent is told to rely on link and sender checks. |
| **Advisory Match Is Not Proof** | A strong advisory match only shows the topic, so the investigator prompt requires another verified warning sign before `likely_scam`. |

---

## Known Limitations & Roadmap

- **Advisory Coverage:** The advisory index has 14 advisories. A scam type outside them gets `match: "none"`, which is reported as "not covered", not as safe. In `eval_advisories.py`, 3 of 8 genuine messages still get a strong match in hybrid mode.
- **Classifier Training Data:** `quick_score` is trained on 5,624 messages, of which 5,574 are the UCI SMS Spam Collection and only 50 are Singapore scam or genuine messages (weighted 25× in training). Some of its hand-written protective patterns are close to the genuine sample messages, so it should be judged on held-out data.
- **Planned (Member 3):** An adversary jailbreak suite for red-teaming the guardrails is planned but not in this repository yet. The QLoRA pipeline for the base LLM exists (see the Cluster page), but no fine-tuned model has been trained or evaluated yet.
- **Cost-Aware Cascade:** `train_quick_score.py` reports how many messages the classifier could decide without the LLM, but the agent does not implement a cascade yet; `quick_score` is one tool the LLM may call.
- **Homoglyph Confusables Map:** The current confusables substitution table in `guardrails.py` covers standard Cyrillic/Greek variants; ongoing expansion is planned against evolving character sets.
- **Prompt Injection Defense:** Current detection utilizes regex pattern matching and structural markdown fencing. Secondary heuristic classification may be added to complement prompt boundaries.
- **Telemetry Observability:** Traces are currently recorded as local `.jsonl` files; optional export to Langfuse/OpenTelemetry is planned.

---

## Team & Module Ownership

| Member | Role | Primary Responsibilities | Key Modules Owned |
| :--- | :--- | :--- | :--- |
| **Member 1** | Agent Lead | Agent loop, reviewer self-correction, guardrails, demo UI, trace logging | `agent/`, `mock_tools/`, `web/` |
| **Member 2** | Tools Lead | MCP server architecture, URL forensics, WHOIS lookup, SPF/DKIM parser | `mcp/server.py`, `mcp/scamlens_tools/` |
| **Member 3** | Models & Red-Team Lead | Advisory search (RAG), `quick_score` classifier and training, S1/S2 baselines, QLoRA fine-tuning. Planned: adversary jailbreak suite | `mcp/scamlens_tools/advisories.py`, `mcp/scamlens_tools/quick_score.py`, `scripts/train_quick_score.py`, `mcp/eval_advisories.py` |
| **Member 4** | Evaluation Lead | Benchmark curation, evaluation harness, agent evaluation scorecard, ablation metrics | `agent/scorecard.py`, `scripts/evaluate_agent.py`, `tests/test_scorecard.py` |
