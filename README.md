# ScamLens: agent, reviewer and guardrails (Member 1)

An AI agent that investigates a suspicious message using tools, has a reviewer check its evidence,
and explains its verdict. See `CONTRACTS.md` for how the other parts plug in.

```
message ─► guardrails ─► investigator loop ⇄ MCP tools ─► reviewer ─► verdict
              │                  │                            │
              └──────────── every step ──► traces/<run_id>.jsonl
```

## How to run it

Every command below runs from the project folder, in a terminal, unless it says **(cluster)**.

### Step 1: one-time setup (your laptop)

```bash
cd ScamLens
python3 -m venv .venv
source .venv/bin/activate              # your prompt now starts with (.venv)
pip install -r requirements.txt        # the agent
pip install -r mcp/requirements.txt    # the real tool server
cp .env.example .env
```

Each time you open a new terminal, run `cd ScamLens` and `source .venv/bin/activate` again.

### Step 2: check the code works (no LLM needed)

```bash
pytest -v                              # agent: 38 tests
cd mcp && python -m pytest && cd ..    # tool server: 49 tests
```

Everything should pass. Run this after every change.

### Step 3: start an LLM

The agent needs an LLM server. Pick one option, then set the matching block in `.env`.

**Option A: on your laptop with Ollama** (easiest; fine for trying things out, not for results)

```bash
ollama pull qwen2.5:7b     # one time, about 4.7 GB
ollama serve               # leave this terminal open; use a second terminal for the rest
```

The `.env` you copied in step 1 is already set up for this (Option A block).

**Option B: on the SMU GPU cluster** (Qwen2.5-14B-Instruct on an A40; use this for all reported results)

*One-time setup* **(cluster)**, logged in to `origami`:

```bash
# vLLM needs Python 3.10-3.12. The system python3 is 3.9 and the module default is 3.14, so name the version.
module load Python/3.12.8-GCCcore-13.3.0
python3 -m venv ~/venvs/vllm
source ~/venvs/vllm/bin/activate
pip install --upgrade pip && pip install vllm          # about 10 minutes

# Download the model once (about 30 GB); the job runs offline from this copy.
export HF_HOME=~/scratch/hf && mkdir -p $HF_HOME
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-14B-Instruct')"

# A key so only you can use your server. Put the same value in your laptop's .env as LLM_API_KEY.
openssl rand -hex 16 > ~/.vllm_key && cat ~/.vllm_key
```

Copy the job script over from your laptop: `scp cluster/serve_llm.sbatch <you>@<origami address>:~/`

*Each session: start the server* **(cluster)**:

```bash
export VLLM_API_KEY=$(cat ~/.vllm_key)
sbatch serve_llm.sbatch                # prints: Submitted batch job <JOBID>
squeue -u $USER                        # PD = waiting in the queue, R = running; note NODELIST (e.g. avenue)
tail -F vllm-<JOBID>.log               # wait for "Application startup complete", then Ctrl+C (the server keeps running)
```

*Each session: connect your laptop* (a terminal you leave open):

```bash
ssh -N -L 8000:<NODELIST>:8000 <you>@<origami address>
```

It shows nothing when it's working. In `.env`, comment out the Option A block, uncomment Option B, and set
`LLM_API_KEY` to the contents of `~/.vllm_key`.

**Either option, check the LLM is reachable:**

```bash
python scripts/check_llm.py            # all 3 checks must pass
```

### Step 4: choose the tools

By default the agent uses the mock tools in `mock_tools/` (fake data, instant, no internet). To use
Member 2's real tools, add this line to `.env`:

```
MCP_SERVER_CMD=python mcp/server.py
```

The real tools look things up on the internet. `SCAMLENS_LOOKUP_MODE` in `.env` controls that
(details in `mcp/README.md`):

| Mode | Use it for |
| --- | --- |
| `live` (default) | The demo and trying your own messages |
| `record` | Once, over the whole test set, to save every lookup to a snapshot |
| `replay` | Evaluation: reads only the snapshot, so every run gets identical answers |

Live lookups for an unknown domain can take 15+ seconds. The agent allows 45 seconds per tool call
(change it with `TOOL_TIMEOUT_S` in `.env`).

### Step 5: use it

| To do this | Run |
| --- | --- |
| Investigate your own message, watching each step live | `python -m agent "DBS: Your account is locked. Verify at dbs-secure.co" --sender DBS` |
| Investigate an email | `python -m agent "Confirm your login at https://bit.ly/x" --channel email --sender "DBS <a@dbs-alerts.test>"` |
| Try a built-in example | `python -m agent --sample s03` |
| Compare with the bare agent (no reviewer, no guardrails) | `python -m agent --sample s03 --system S3` |
| Run all 10 examples, one result line each | `python scripts/smoke_test.py` |
| Run a few examples with every step shown | `python scripts/smoke_test.py -v --only s01,g05` |
| Replay the last run | `python scripts/show_trace.py --latest` |
| Open the demo app in your browser | `streamlit run app/streamlit_app.py` |
| Stop a run | `Ctrl+C` |

Built-in examples (in `data/sample_messages.jsonl`): `s01` to `s05` are scams, `g01` to `g05` are genuine.
Add `--full` to `python -m agent` or `show_trace.py` to see long results without shortening.
Every run is saved to `traces/<run id>.jsonl`; smoke tests get a unique tag (e.g. `s01-S4-smoke-152001`).

### Step 6: shut down

```bash
# Laptop: close the tunnel (Ctrl+C in its terminal); stop Ollama if you used it (Ctrl+C, or quit the Ollama app)

# Cluster: stop the GPU job, otherwise it holds the GPU until its time limit
squeue -u $USER                        # find the JOBID
scancel <JOBID>
exit                                   # log out
```

### Cluster troubleshooting

| Problem | Cause and fix |
| --- | --- |
| `sbatch: error: QOSMaxCpuPerJobLimit` | Too many CPUs requested. The script asks for 4; check limits with `sacctmgr show qos format=name%20,maxtrespu%40,maxtres%40 -p` |
| Log shows `python3.9` or `unsupported operand type(s) for \|` | The venv was built with the old system Python. Rebuild it after `module load Python/3.12.8-GCCcore-13.3.0` |
| `libpython3.11.so... cannot open shared object file` | The venv was built with a different Python module than the one loaded. Load the matching module, or rebuild |
| `Could not find nvcc` | GPU nodes have no CUDA compiler. The script sets `VLLM_USE_FLASHINFER_SAMPLER=0` to avoid needing it |
| Job stays `PD (Priority)` or `PD (Resources)` | Waiting for a GPU. Wait, shorten `--time`, or change `--gres` to `gpu:l40s:1` |
| A plain `--gres=gpu:1` test gives a GTX 1080 Ti | Always name the GPU type; vLLM can't use GPUs that old |
| `check_llm.py` can't connect | The tunnel is closed, or the job ended. Check `squeue -u $USER`; jobs can be pre-empted and restarted on another node, so reopen the tunnel with the new `NODELIST` |
| `vllm-<JOBID>.log: No such file` | Replace `<JOBID>` with the real number. The log only appears once the job starts; `tail -F` waits for it |
| Long commands stop when you log out | Run them inside `tmux new -s setup`; detach with `Ctrl+B` then `D`, reattach with `tmux attach -t setup` |

### For teammates

Member 4, calling the agent from Python:

```python
from agent import preset, run_batch
results = run_batch(messages, preset("S4", disabled_tools=["search_advisories"]), tag="r1")
```

Use `SCAMLENS_LOOKUP_MODE=replay` for every evaluation run.

Using the tools from Claude Code (VS Code or terminal): `.mcp.json` registers `mcp/server.py` as the `scamlens` server. Open the project, approve it when asked, and check with `/mcp`.

## What's where

| File | What it does |
| --- | --- |
| `agent/guardrails.py` | Strips invisible characters, masks personal data, extracts clues, normalises look-alike letters, detects hidden instructions, fences the message |
| `agent/investigator.py` | **The agent loop**: LLM → tool calls → results → repeat until `submit_verdict`. Enforces the tool budget |
| `agent/reviewer.py` | Layer 1: do the cited evidence ids exist? Layer 2: does each claim match its evidence (LLM)? |
| `agent/run.py` | `run_scamlens()` and `run_batch()`: what the evaluation and the demo call |
| `agent/config.py` | Every knob, plus the `S3`/`S4` presets. Ablations are flags here |
| `agent/prompts.py` | All prompt text |
| `agent/tools_client.py` | MCP client: starts the tool server and calls tools |
| `agent/llm.py` | OpenAI-compatible client (vLLM, Ollama or hosted). Share with Member 3 |
| `mock_tools/server.py` | Fake MCP tools with the agreed shapes. Still the source of `search_advisories` and `quick_score` until Member 3's are ready |
| `mcp/` | The real MCP tool server (link, sender, email headers, conversation, QR); see `mcp/README.md` |
| `app/streamlit_app.py` | Demo UI |
| `cluster/serve_llm.sbatch` | Runs the LLM on the SMU GPU cluster (A40, Python 3.12.8, offline) |
| `docs/model_choice.pdf` | Why we use Qwen2.5-14B-Instruct |
| `scripts/check_llm.py`, `scripts/smoke_test.py` | "Is the LLM up?" and "does the agent work?" checks |
| `scripts/show_trace.py`, `agent/console.py` | Replay a saved trace / live printing of each step |
| `tests/` | 38 tests; they run without a GPU using a scripted fake LLM |

## Design decisions (for the report)

| Decision | Why |
| --- | --- |
| The agent finishes by calling a `submit_verdict` **tool** | Open models produce structured tool arguments more reliably than free-form JSON |
| Short evidence ids (`T1`, `H1`) assigned by the harness | Models copy them reliably (long server ids get mangled), and they make faithfulness checkable |
| Clues are extracted **before** look-alike normalisation | A Cyrillic `о` in a domain is evidence; normalising first would destroy it. The LLM reads the normalised text, while tools get the raw link |
| Harness findings are citable evidence (`H1`) | "Contains a hidden instruction to the AI" is a real warning sign with no tool behind it |
| A detected hidden instruction is reported as a warning sign, not just blocked | Genuine senders never address an AI, so it's strong scam evidence |
| Budget hit or last step → only `submit_verdict` is offered, and it's forced | The agent can't overspend or loop forever |
| Fallbacks when the model writes the verdict as text (`verdict_via`) | Found by testing with a small real model; logged so we can report how often it happens |
| The reviewer judges each finding as supported or not, instead of listing issues | Found on the cluster model: asked to "list the issues", it invented one for every finding, even correct ones |
| "Could not check" is a gap, not a warning sign (agent and reviewer prompts) | Found with the real tools: an unverifiable hotline number turned a genuine DBS alert into a false alarm |
| Reviewer layer 1 is deterministic and runs first | Free, can't be talked out of its rule, and saves an LLM call on sloppy drafts |
| Reviewer sends back once; if it still fails, unsupported findings are dropped | Matches the proposal; the user never sees a claim without evidence |
| The retry shares the same 6-call budget | Keeps cost predictable |
| A repeated identical tool call returns the earlier result (same evidence id) for free | Found in testing: after the reviewer sends a draft back, models tend to re-run checks they already did |
| Disabled tools are removed from the tool list, not made to fail | A cleaner ablation: the agent can't even try them |
| Tool errors come back as results, never exceptions | The agent can read what went wrong and carry on |
| `MCP_SERVER_CMD=python ...` always uses the agent's own Python | Otherwise the server can start under a Python without its packages |

## Known limitations / TODO

- `mcp/server.py` has the real link, sender and email tools; `search_advisories` and `quick_score` are still the mock versions until Member 3's are added.
- The confusables map in `guardrails.py` is small. Extend it as the adversary finds new tricks.
- The injection detector is regex-based. The fence and the prompt are the main defence; the detector is a bonus signal.
- Optional: send traces to Langfuse as well as JSOL.

## 👥 Team & Module Ownership

| Name | Role | Primary Responsibility | Key Files & Modules Owned |
| :--- | :--- | :--- | :--- |
| **Member 1** | Agent Lead | Agent loop, reviewer self-correction, guardrails, demo UI | `src/agents/`, `src/guardrails/`, `app.py` |
| **Member 2** | Tools Lead | MCP server setup, URL forensics, SPF/DKIM header parser | `mcp_server/`, `src/tools/` |
| **Member 3** | Models & Red-Team Lead | QLoRA fine-tuning, RAG advisory index, adversary agent | `notebooks/qlora/`, `src/rag/`, `src/adversary/` |
| **Member 4** | Evaluation Lead | Benchmark dataset curation, evaluation harness, LLM judge | `evaluation/`, `data/benchmark_300.json` |
