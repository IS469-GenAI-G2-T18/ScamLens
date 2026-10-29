# ScamLens: agent, reviewer and guardrails (Member 1)

An AI agent that investigates a suspicious message using tools, has a reviewer check its evidence,
and explains its verdict. See `CONTRACTS.md` for how the other parts plug in.

```
message ─► guardrails ─► investigator loop ⇄ MCP tools ─► reviewer ─► verdict
              │                  │                            │
              └──────────── every step ──► traces/<run_id>.jsonl
```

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
| `app/streamlit_app.py` | Demo UI |
| `cluster/serve_llm.sbatch` | Runs the LLM on the SMU GPU cluster |
| `scripts/check_llm.py`, `scripts/smoke_test.py` | "Is the LLM up?" and "does the agent work?" checks |
| `scripts/show_trace.py`, `agent/console.py` | Replay a saved trace / live printing of each step |
| `tests/` | 35 tests; they run without a GPU using a scripted fake LLM |

## Setup (your laptop)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then edit it
pytest                        # should be all green, no LLM needed
```

## Running the LLM on the SMU GPU cluster

Check SMU's cluster docs for partition names, GPU types and time limits, then adjust
`cluster/serve_llm.sbatch` to match.

```bash
# on the cluster login node, one time:
python3 -m venv ~/venvs/vllm && source ~/venvs/vllm/bin/activate && pip install vllm

# each session:
export VLLM_API_KEY=<long random string>      # put the same value in your laptop's .env as LLM_API_KEY
sbatch cluster/serve_llm.sbatch
squeue -u $USER                               # wait for state R; note the node name
tail -f vllm-<jobid>.log                      # wait for "Application startup complete"
```

```bash
# on your laptop, in another terminal (keep it open):
ssh -N -L 8000:<node>:8000 <you>@<login-node>
python scripts/check_llm.py                   # all 3 checks must pass
```

**Quick local alternative** (slower, weaker model, fine for plumbing tests):
`ollama pull qwen2.5:7b`, then set `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen2.5:7b`,
`LLM_API_KEY=ollama`. Don't report results from a different model than the one used for S1 and S2.

## Using it

```bash
python -m agent "DBS: Your account is locked. Verify at dbs-secure.co within 24h." --sender DBS   # watch it live
python -m agent --sample s03                  # a message from data/sample_messages.jsonl
python -m agent --sample s03 --system S3      # bare agent, for comparison
python scripts/smoke_test.py                  # all 10 samples, one progress line each
python scripts/smoke_test.py -v --only s01,g01   # with every step live
python scripts/show_trace.py --latest         # replay the most recent trace
streamlit run app/streamlit_app.py            # demo
```

From Python (Member 4):

```python
from agent import preset, run_batch
results = run_batch(messages, preset("S4", disabled_tools=["search_advisories"]), tag="r1")
```

Switching to Member 2's real tool server: set `MCP_SERVER_CMD=python path/to/server.py` in `.env`.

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

- `mock_tools/server.py` uses made-up data; replace it with Member 2's and Member 3's servers.
- The confusables map in `guardrails.py` is small. Extend it as the adversary finds new tricks.
- The injection detector is regex-based. The fence and the prompt are the main defence; the detector is a bonus signal.
- Optional: send traces to Langfuse as well as JSONL.
