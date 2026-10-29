# ScamLens: Agent, Reviewer, and Guardrails

An AI-powered anti-phishing investigation system that analyzes suspicious messages using forensic tools, verifies findings with an automated self-correcting reviewer, and outputs an evidence-backed risk verdict.

```
Incoming Message ──► Guardrails ──► Investigator Loop ⇄ MCP Forensic Tools ──► Reviewer ──► Final Verdict
                         │                   │                                     │
                         └───────────────────┴─── Recorded at every step ──────────┴─► traces/<run_id>.jsonl
```

For integration contracts and inter-member schemas, see [CONTRACTS.md](CONTRACTS.md).

---

## Table of Contents

- [How to Run ScamLens](#how-to-run-scamlens)
  - [Step 1: One-Time Setup (Your Laptop)](#step-1-one-time-setup-your-laptop)
  - [Step 2: Verify Code & Tests (No LLM Required)](#step-2-verify-code--tests-no-llm-required)
  - [Step 3: Start an LLM Backend (Choose Option A OR Option B)](#step-3-start-an-llm-backend-choose-option-a-or-option-b)
    - [Option A: Local LLM via Ollama (Laptop Only)](#option-a-local-llm-via-ollama-laptop-only)
    - [Option B: Remote LLM on SMU GPU Cluster (origami + A40)](#option-b-remote-llm-on-smu-gpu-cluster-origami--a40)
    - [Verification: Test LLM Connectivity & Tool Calling](#verification-test-llm-connectivity--tool-calling)
  - [Step 4: Choose Tool Configuration (Mock vs. Real MCP)](#step-4-choose-tool-configuration-mock-vs-real-mcp)
  - [Step 5: Launch the Web Demo (Streamlit)](#step-5-launch-the-web-demo-streamlit)
  - [Step 6: Run Investigations](#step-6-run-investigations)
  - [Step 7: Teardown & Resource Cleanup](#step-7-teardown--resource-cleanup)
- [Cluster Troubleshooting](#cluster-troubleshooting)
- [Teammate Integration Guide](#teammate-integration-guide)
- [Repository Structure (What's Where)](#repository-structure-whats-where)
- [Key Design Decisions (For Report Reference)](#key-design-decisions-for-report-reference)
- [Known Limitations & Roadmap](#known-limitations--roadmap)
- [Team & Module Ownership](#team--module-ownership)

---

## How to Run ScamLens

> **Terminal Note:** All commands run from the root `ScamLens` directory on your local laptop, **unless explicitly marked as `[CLUSTER]`**.

---

### Step 1: One-Time Setup (Your Laptop)

Set up a clean virtual environment and install the required dependencies for both the agent framework and the MCP forensic tool server.

```bash
# 1. Navigate to the project directory
cd ScamLens

# 2. Create a Python 3.10-3.12 virtual environment
python3 -m venv .venv

# 3. Activate the virtual environment
# Windows (PowerShell / CMD):
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate
# Note: Your terminal prompt will now be prefixed with (.venv)

# 4. Install agent dependencies and MCP tool server dependencies
pip install -r requirements.txt        # Agent, guardrails, reviewer, and CLI
pip install -r mcp/requirements.txt    # Real MCP tool server & forensics libraries

# 5. Initialize environment variables from the template
cp .env.example .env
# Windows CMD alternative: copy .env.example .env
```

> [!TIP]
> Whenever you open a new terminal window for this project, remember to run:
> ```bash
> cd ScamLens && source .venv/bin/activate   # (or .venv\Scripts\activate on Windows)
> ```

---

### Step 2: Verify Code & Tests (No LLM Required)

Verify that your Python environment and packages are working properly before starting an LLM. The agent tests use a scripted fake LLM (`tests/fake_llm.py`), and the tool tests use a recorded lookup snapshot and a fake network, so no GPU or internet is needed.

```bash
# Run agent, guardrail, and reviewer unit tests (38 tests)
pytest -v

# Run MCP tool tests, including search_advisories and quick_score (76 tests)
cd mcp && python -m pytest && cd ..
```

All tests should pass (`114 passed` in total). Run this suite after making any code modifications.

---

### Step 3: Start an LLM Backend (Choose Option A OR Option B)

ScamLens requires an OpenAI-compatible LLM endpoint that supports structured tool calling (function calling).

> [!IMPORTANT]
> **CRITICAL: Choose EITHER Option A OR Option B below. Do NOT execute commands from both options!**
>
> | Backend | Where it Runs | Model | Best For | Hardware Needed |
> | :--- | :--- | :--- | :--- | :--- |
> | **Option A (Local)** | Local laptop | `Qwen2.5-7B` | Quick development, testing logic, UI trials | Modern laptop (CPU/GPU) |
> | **Option B (Cluster)** | SMU GPU Cluster | `Qwen2.5-14B-Instruct` | Official evaluation, benchmark scoring, final report | SMU Origami account + NVIDIA A40 |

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

*Use this option for official evaluations and benchmark scoring using `Qwen/Qwen2.5-14B-Instruct`.*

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
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-14B-Instruct')"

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
Open a dedicated terminal on your laptop and forward traffic to the compute node:

```bash
# Replace <NODELIST> with the node from squeue (e.g. avenue) and <you>@<origami address> with your credentials
ssh -N -L 8000:<NODELIST>:8000 <you>@<origami address>
```
*Keep this terminal open.* It produces no output while working, maintaining the secure bridge to port 8000.

##### Phase B.5: Update Local `.env` Configuration `[LAPTOP]`
In your laptop's `.env` file:
1. Comment out the Option A block with `#`.
2. Uncomment the Option B block and paste your cluster key:
```env
# Option B: SMU GPU cluster via SSH tunnel
LLM_BASE_URL=http://localhost:8000/v1
LLM_API_KEY=<PASTE_VALUE_FROM_~/.vllm_key>
LLM_MODEL=Qwen/Qwen2.5-14B-Instruct
LLM_TIMEOUT_S=120
```

---

#### Verification: Test LLM Connectivity & Tool Calling

Regardless of whether you chose **Option A** or **Option B**, run this connectivity check on your laptop:

```bash
python scripts/check_llm.py
```

This script verifies three essential capabilities:
1. **Reachable:** Connects to `LLM_BASE_URL` and lists available models.
2. **Chat works:** Performs basic text generation.
3. **Tool calling works:** Validates structured function calling (`hermes` tool call parser).

All 3 checks must pass before proceeding to investigations.

---

### Step 4: Choose Tool Configuration (Mock vs. Real MCP)

By default, the agent uses internal **mock tools** (`mock_tools/`). These return simulated forensic data instantly without requiring an internet connection.

To connect the real MCP tool server, update `.env`:

```env
# Point agent to the real MCP tool server
MCP_SERVER_CMD=python mcp/server.py
```

The real server offers 7 tools:

| Tool | What it checks |
| :--- | :--- |
| `check_link` | Short-link redirects, official or look-alike domain, domain age (RDAP), mail server, first HTTPS certificate, known-bad link lists |
| `check_sender` | SMS sender IDs, phone numbers (country, mobile vs. hotline), email display-name mismatches |
| `check_email_headers` | SPF, DKIM and DMARC results, Reply-To and Return-Path domains |
| `check_qr` | QR codes in an image; links are checked like `check_link`, SGQR/PayNow codes are unpacked |
| `check_conversation` | Warning signs across a whole chat, the line where each first appears, and the scam pattern they match |
| `search_advisories` | Hybrid search (MiniLM embeddings + TF-IDF, merged by reciprocal rank fusion) over 14 official scam advisories in `mcp/data/advisories.csv` |
| `quick_score` | Wording-only scam probability from a trained TF-IDF + logistic regression model (`mcp/data/quick_score/linear_model.json`) |

> [!NOTE]
> `search_advisories` downloads the `all-MiniLM-L6-v2` embedding model on first use, and the server loads it in the background at start-up. Without `sentence-transformers` it falls back to keyword search and says so in its result. Settings: `SCAMLENS_ADVISORY_SEARCH` (`hybrid`, `embedding` or `keyword`) and `SCAMLENS_QUICK_SCORE_MODEL` (`builtin`, a path to a `linear_model.json`, or a HuggingFace model). See [mcp/README.md](mcp/README.md).

#### Forensic Lookup Modes (`SCAMLENS_LOOKUP_MODE` in `.env`)

| Mode | Purpose | Description |
| :--- | :--- | :--- |
| `live` *(default)* | Interactive trials & demo | Queries real-time APIs (Google Safe Browsing, URLhaus, WHOIS, DNS). Lookups can take 15+ seconds. |
| `record` | Test set snapshot creation | Runs live lookups once across the test set and serializes responses to `mcp/data/lookup_snapshot.json`. |
| `replay` | Evaluation benchmarks | Reads lookups exclusively from the saved snapshot. Eliminates network variance for 100% reproducible results. |

> [!NOTE]
> Live lookups for unknown domains can take 15+ seconds. The agent allows up to 45 seconds per tool call by default (configured via `TOOL_TIMEOUT_S` in `.env`).

---

### Step 5: Launch the Web Demo (Streamlit)

For an interactive browser-based experience with live progress indicators, system toggles, ablation controls, and visual trace inspectors:

```bash
# Launch interactive graphical user interface in your browser
streamlit run app/streamlit_app.py
```

Once running, navigate to `http://localhost:8501` in your browser. The web UI allows you to:
- Paste arbitrary suspicious messages or pick from preset case studies.
- Toggle between System S4 (full pipeline) and System S3 (bare baseline) or selectively ablate individual tools.
- View structured verdicts, evidence citations (`T1`, `H1`), and full step-by-step reasoning traces.

The app reads `.env` once at start-up, so restart Streamlit after changing it.

---

### Step 6: Run Investigations

Run investigations through the CLI, test against pre-packaged benchmark samples, run batch smoke tests, or inspect execution traces.

#### 1. Investigate Custom Messages via CLI

```bash
# Investigate an SMS message with a custom sender tag
python -m agent "DBS: Your account is locked. Verify at dbs-secure.co" --sender DBS

# Investigate a phishing email with full sender address
python -m agent "Confirm your login at https://bit.ly/x" --channel email --sender "DBS <a@dbs-alerts.test>"

# Show full untruncated model thoughts and tool payloads
python -m agent "DBS: Your account is locked. Verify at dbs-secure.co" --sender DBS --full
```

#### 2. Investigate Pre-Packaged Benchmark Samples
Built-in samples are defined in `data/sample_messages.jsonl` (`s01`–`s05` are scam cases; `g01`–`g05` are genuine cases):

```bash
# Run investigation on sample scam message s03 (default: System S4 full pipeline)
python -m agent --sample s03

# Run ablation: System S3 (bare agent without guardrails or reviewer self-correction)
python -m agent --sample s03 --system S3
```

#### 3. Run Batch Smoke Tests

```bash
# Run all 10 sample messages, displaying a one-line summary per message
python scripts/smoke_test.py

# Run specific samples with verbose live step-by-step trace output
python scripts/smoke_test.py -v --only s01,g05
```

#### 4. Replay and Inspect Traces

Every investigation generates a structured audit log in `traces/<run_id>.jsonl`.

```bash
# Replay the most recent investigation trace in your terminal
python scripts/show_trace.py --latest

# Replay a specific trace file with full untruncated content
# (smoke-test traces are named <message id>-<system>-smoke-<HHMMSS>.jsonl)
python scripts/show_trace.py traces/s01-S4-smoke-143012.jsonl --full
```

#### 5. Evaluate the Advisory Search and Retrain the Classifier

```bash
# Hit@1, hit@3 and MRR for search_advisories on mcp/data/advisory_eval.csv
cd mcp && python eval_advisories.py && cd ..

# Retrain quick_score on mcp/data/training/ (overwrites linear_model.json; add --output <path> to save elsewhere)
python scripts/train_quick_score.py
```

---

### Step 7: Teardown & Resource Cleanup

To free resources when you are finished working:

#### If you used Option A (Ollama):
- Press `Ctrl+C` in the `ollama serve` terminal window, or quit the Ollama desktop app.

#### If you used Option B (Cluster):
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
| `mcp/data/` | Reference & Model Data | Official brand domains and contacts, `advisories.csv` (14 advisories), `advisory_eval.csv`, training data, `quick_score/linear_model.json` |
| `mcp/eval_advisories.py` | Evaluation Utility | Measures advisory search hit@1, hit@3, MRR and false strong matches for each search method |
| `mcp/tests/` | Tool Tests | 76 offline tests for the tools, advisory search, classifier, and contract compatibility with the mock |
| `app/streamlit_app.py` | Web UI | Streamlit demo with a live step-by-step view, timer, and S3/S4 and ablation settings |
| `cluster/serve_llm.sbatch` | Cluster Job Script | SLURM batch script for running vLLM on an A40 GPU on SMU Origami |
| `docs/model_choice.pdf` | Documentation | Empirical benchmark and rationale for choosing Qwen2.5-14B-Instruct |
| `docs/diagrams/` | Documentation | Architecture diagrams (simple and detailed), as Mermaid/PlantUML sources and PNGs |
| `scripts/check_llm.py` | Diagnostic Utility | Pre-flight verification script for LLM connectivity and tool calling capability |
| `scripts/smoke_test.py` | Diagnostic Utility | Fast verification test across 10 benchmark messages with live console metrics |
| `scripts/show_trace.py` | Trace Inspector | CLI utility to replay and inspect detailed execution traces |
| `scripts/train_quick_score.py` | Training Script | Trains and evaluates the `quick_score` classifier (TF-IDF + logistic regression, or optional DistilBERT fine-tuning) |
| `tests/` | Unit Tests | 38 automated test cases covering guardrails, investigator loop, reviewer logic, and fallbacks |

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
- **Planned (Member 3):** QLoRA fine-tuning and an adversary jailbreak suite for red-teaming the guardrails are planned but not in this repository yet.
- **Cost-Aware Cascade:** `train_quick_score.py` reports how many messages the classifier could decide without the LLM, but the agent does not implement a cascade yet; `quick_score` is one tool the LLM may call.
- **Homoglyph Confusables Map:** The current confusables substitution table in `guardrails.py` covers standard Cyrillic/Greek variants; ongoing expansion is planned against evolving character sets.
- **Prompt Injection Defense:** Current detection utilizes regex pattern matching and structural markdown fencing. Secondary heuristic classification may be added to complement prompt boundaries.
- **Telemetry Observability:** Traces are currently recorded as local `.jsonl` files; optional export to Langfuse/OpenTelemetry is planned.

---

## Team & Module Ownership

| Member | Role | Primary Responsibilities | Key Modules Owned |
| :--- | :--- | :--- | :--- |
| **Member 1** | Agent Lead | Agent loop, reviewer self-correction, guardrails, demo UI, trace logging | `agent/`, `mock_tools/`, `app/streamlit_app.py` |
| **Member 2** | Tools Lead | MCP server architecture, URL forensics, WHOIS lookup, SPF/DKIM parser | `mcp/server.py`, `mcp/scamlens_tools/` |
| **Member 3** | Models & Red-Team Lead | Advisory search (RAG), `quick_score` classifier and training, S1/S2 baselines. Planned: QLoRA fine-tuning, adversary jailbreak suite | `mcp/scamlens_tools/advisories.py`, `mcp/scamlens_tools/quick_score.py`, `scripts/train_quick_score.py`, `mcp/eval_advisories.py` |
| **Member 4** | Evaluation Lead | Benchmark curation, evaluation harness, automated LLM judge, metrics | Not in this repository yet |
