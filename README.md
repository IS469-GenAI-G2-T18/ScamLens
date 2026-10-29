# ScamLens: agent, reviewer and guardrails (Member 1)

An AI agent that investigates a suspicious message using tools, has a reviewer check its evidence,
and explains its verdict. See `CONTRACTS.md` for how the other parts plug in.

```
message ─► guardrails ─► investigator loop ⇄ MCP tools ─► reviewer ─► verdict
              │                  │                            │
              └──────────── every step ──► traces/<run_id>.jsonl
```

## How to run it

Every command below runs from the project folder, in a terminal.

### Step 1: one-time setup

```bash
cd ScamLens
python3 -m venv .venv
source .venv/bin/activate          # your prompt now starts with (.venv)
pip install -r requirements.txt
cp .env.example .env
```

Each time you open a new terminal, run `cd ScamLens` and `source .venv/bin/activate` again.

### Step 2: check the code works (no LLM needed)

```bash
pytest -v
```

All 35 tests should say `PASSED`. Run this after every change.

### Step 3: start an LLM

The agent needs an LLM server. Pick one option.

**Option A: on your laptop with Ollama** (easiest, fine for trying it out)

```bash
ollama pull qwen2.5:7b     # one time, about 4.7 GB
ollama serve               # leave this terminal open; use a second terminal for the rest
```

The `.env` you copied in step 1 is already set up for this (Option A block), so there's nothing to edit.

**Option B: on the SMU GPU cluster** (the model used for the real results)

Check SMU's cluster docs for partition names, GPU types and time limits, then adjust
`cluster/serve_llm.sbatch` to match.

```bash
# on the cluster login node, one time (vLLM needs Python 3.10-3.12; the system python3 is 3.9):
module load Python/3.12.8-GCCcore-13.3.0
python3 -m venv ~/venvs/vllm && source ~/venvs/vllm/bin/activate && pip install vllm

# on the cluster, each session:
export VLLM_API_KEY=<long random string>      # put the same value in .env as LLM_API_KEY
sbatch cluster/serve_llm.sbatch
squeue -u $USER                               # wait for state R; note the node name
tail -f vllm-<jobid>.log                      # wait for "Application startup complete"

# on your laptop, in a terminal you leave open:
ssh -N -L 8000:<node>:8000 <you>@<login-node>
```

In `.env`, comment out the Option A block, uncomment the Option B block, and set `LLM_API_KEY`
to your `VLLM_API_KEY`. Report results from this model only, because S1 to S4 must all use the same one.

**Either option, check the LLM is reachable:**

```bash
python scripts/check_llm.py        # all 3 checks must pass
```

### Step 4: use it

| To do this | Run |
|---|---|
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
Every run is saved to `traces/<run id>.jsonl`.

### For teammates

Member 4, calling the agent from Python:

```python
from agent import preset, run_batch
results = run_batch(messages, preset("S4", disabled_tools=["search_advisories"]), tag="r1")
```

Switching from the mock tools to the real ones: set `MCP_SERVER_CMD=python mcp/server.py` in `.env` (setup in `mcp/README.md`).

Using the tools from Claude Code (VS Code or terminal): `.mcp.json` registers `mcp/server.py` as the `scamlens` server. Open the project, approve it when asked, and check with `/mcp`.

## What's where

| File | What it does |
|---|---|
| `agent/guardrails.py` | Strips invisible characters, masks personal data, extracts clues, normalises look-alike letters, detects hidden instructions, fences the message |
| `agent/investigator.py` | **The agent loop**: LLM → tool calls → results → repeat until `submit_verdict`. Enforces the tool budget |
| `agent/reviewer.py` | Layer 1: do the cited evidence ids exist? Layer 2: does each claim match its evidence (LLM)? |
| `agent/run.py` | `run_scamlens()` and `run_batch()`: what the evaluation and the demo call |
| `agent/config.py` | Every knob, plus the `S3`/`S4` presets. Ablations are flags here |
| `agent/prompts.py` | All prompt text |
| `agent/tools_client.py` | MCP client: starts the tool server and calls tools |
| `agent/llm.py` | OpenAI-compatible client (vLLM, Ollama or hosted). Share with Member 3 |
| `mock_tools/server.py` | Fake MCP tools with the agreed shapes, until the real ones are ready |
| `mcp/` | The real MCP tool server (link, sender, email headers, QR); see `mcp/README.md` |
| `app/streamlit_app.py` | Demo UI |
| `cluster/serve_llm.sbatch` | Runs the LLM on the SMU GPU cluster |
| `scripts/check_llm.py`, `scripts/smoke_test.py` | "Is the LLM up?" and "does the agent work?" checks |
| `scripts/show_trace.py`, `agent/console.py` | Replay a saved trace / live printing of each step |
| `tests/` | 35 tests; they run without a GPU using a scripted fake LLM |

## Design decisions (for the report)

| Decision | Why |
|---|---|
| The agent finishes by calling a `submit_verdict` **tool** | Open models produce structured tool arguments more reliably than free-form JSON |
| Short evidence ids (`T1`, `H1`) assigned by the harness | Models copy them reliably (long server ids get mangled), and they make faithfulness checkable |
| Clues are extracted **before** look-alike normalisation | A Cyrillic `о` in a domain is evidence; normalising first would destroy it. The LLM reads the normalised text, while tools get the raw link |
| Harness findings are citable evidence (`H1`) | "Contains a hidden instruction to the AI" is a real warning sign with no tool behind it |
| A detected hidden instruction is reported as a warning sign, not just blocked | Genuine senders never address an AI, so it's strong scam evidence |
| Budget hit or last step → only `submit_verdict` is offered, and it's forced | The agent can't overspend or loop forever |
| Fallbacks when the model writes the verdict as text (`verdict_via`) | Found by testing with a small real model; logged so we can report how often it happens |
| Reviewer layer 1 is deterministic and runs first | Free, can't be talked out of its rule, and saves an LLM call on sloppy drafts |
| Reviewer sends back once; if it still fails, unsupported findings are dropped | Matches the proposal; the user never sees a claim without evidence |
| The retry shares the same 6-call budget | Keeps cost predictable |
| A repeated identical tool call returns the earlier result (same evidence id) for free | Found in testing: after the reviewer sends a draft back, models tend to re-run checks they already did |
| Disabled tools are removed from the tool list, not made to fail | A cleaner ablation: the agent can't even try them |
| Tool errors come back as results, never exceptions | The agent can read what went wrong and carry on |

## Known limitations / TODO

- `mcp/server.py` has the real link, sender and email tools; `search_advisories` and `quick_score` are still the mock versions until Member 3's are added.
- The confusables map in `guardrails.py` is small. Extend it as the adversary finds new tricks.
- The injection detector is regex-based. The fence and the prompt are the main defence; the detector is a bonus signal.
- Optional: send traces to Langfuse as well as JSONL.
