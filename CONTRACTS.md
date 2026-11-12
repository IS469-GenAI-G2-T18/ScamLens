# ScamLens team contracts

These are the interfaces between team members. If you need to change one, tell the whole team first,
because other people's code depends on it. Status: **draft for day-1 sign-off**.

## 1. Input message (everyone → agent)

```json
{"id": "m042", "text": "DBS: Your account is locked...", "channel": "sms",
 "sender": "DBS", "headers": null, "label": "scam"}
```

| Field | Required | Notes |
|---|---|---|
| `id` | for evaluation | Used in run ids (`m042-r1`) and trace file names |
| `text` | yes | The message body, exactly as received |
| `channel` | yes | `sms`, `email` or `chat` |
| `sender` | no | SMS sender ID, phone number, or `Display Name <address>` for email |
| `headers` | no | Raw email headers, email only |
| `label`, anything else | no | Ignored by the agent; Member 4's answer key lives here |

## 2. Tools (Members 2 and 3 → agent), served over MCP

Tool **names, argument names and descriptions** are what the LLM sees. Write clear descriptions,
because they directly change how well the agent chooses tools.

Every tool returns a JSON object with `"ok": true`, or `{"ok": false, "error": "..."}`.
Tools must **never** crash the server; return an error object instead.

| Tool | Owner | Arguments | Returns (at least) |
|---|---|---|---|
| `check_link` | M2 | `url: str` (exactly as in the message) | `domain`, `registered_domain`, `is_official`, `official_owner`, `lookalike_of`, `lookalike_reason`, `contains_non_ascii`, `is_shortener`, `age_days` |
| `check_sender` | M2 | `sender: str`, `channel: str` | `type` (`email`/`phone`/`sms_sender_id`), `is_official` or `is_registered`, `official_owner`; for email also `display_name`, `domain`, `claimed_org`, `display_name_mismatch`; for phones `is_overseas` |
| `check_email_headers` | M2 | `headers: str` | `from_domain`, `reply_to_domain`, `return_path_domain`, `reply_to_mismatch`, `spf`, `dkim`, `dmarc` |
| `search_advisories` | M3 | `query: str`, `k: int = 3` | `results: [{title, snippet, source, score}]`, with `score` from 0 to 1 |
| `quick_score` | M3 | `text: str` | `scam_prob` (0 to 1), `model` |
| `check_conversation` | M2 | `text: str` (the whole chat, one message per line) | `signals`, `matched_patterns`, `first_request`, `risk` |

Extra fields are fine. Renaming or removing fields is a contract change.
`mock_tools/server.py` is a working reference implementation of these shapes.

**Recorded lookups (M4):** during evaluation, tools read from the snapshot instead of doing live lookups.
The agent doesn't need to know; this is internal to the tool server.

## 3. Verdict (agent → user, demo and evaluation)

```json
{
  "risk": "likely_scam",
  "findings": [{"claim": "The link is a look-alike of dbs.com.sg", "evidence": ["T1"]}],
  "could_not_check": ["The sender's phone number was not provided"],
  "next_steps": ["Do not click the link", "Call DBS using the number on your card"]
}
```

- `risk` is one of `likely_scam`, `unsure`, `likely_genuine`.
- **Evidence ids:** `T1, T2, ...` are tool results, numbered in the order they were made in the run.
  `H1, H2, ...` are harness notes (invisible characters, look-alike letters, hidden instructions).
- For the scam/not-scam metrics, M4 treats `unsure` as **not scam**, unless the team agrees otherwise.

## 4. Run result (`run_scamlens()` → Member 4)

```python
from agent import preset, run_scamlens, run_batch
r = run_scamlens(message, preset("S4"))
rs = run_batch(messages, preset("S4", disabled_tools=["check_link"]), tag="r1")
```

| Field | Meaning |
|---|---|
| `run_id`, `message_id` | `m042-r1` style ids |
| `verdict` | Section 3 |
| `tool_calls`, `tools_used` | Number and ordered names of real tool calls (excludes `submit_verdict`) |
| `llm_calls`, `prompt_tokens`, `completion_tokens`, `latency_s` | Cost and speed |
| `review_rounds`, `review_approved` | Self-correction metrics (`None` when the reviewer is off) |
| `injection_detected` | Harness detector fired |
| `verdict_via` | `tool` (normal), `text_json`/`json_fallback` (the model didn't use the tool properly), `step_limit`; S1/S2 also `fallback` (no readable verdict) |
| `trace_path`, `error` | Trace file; `error` is set only if the run crashed |

**Systems and ablations** are config flags, not code changes:

| Run | Config |
|---|---|
| S1 (zero-shot) | `preset("S1")`, zero-shot direct LLM inference with no tools |
| S2 (sequential) | `preset("S2")`, fixed sequential tool execution pipeline + 1 synthesis turn |
| S3 (bare agent) | `preset("S3")`, dynamic ReAct loop without reviewer or guardrails |
| S4 (full) | `preset("S4")`, full pipeline with guardrails, dynamic ReAct loop, and reviewer |
| No link checker | `preset("S4", disabled_tools=["check_link"])` |
| No sender checker | `preset("S4", disabled_tools=["check_sender"])` |
| No RAG | `preset("S4", disabled_tools=["search_advisories"])` |
| No fine-tuned score | `preset("S4", disabled_tools=["quick_score"])` |
| No reviewer | `preset("S4", use_reviewer=False)` |
| No guardrails | `preset("S4", use_guardrails=False)` |

The tool budget (10 calls, `AgentConfig.tool_budget`) stays on in every system, so cost comparisons are fair.

## 5. Trace format (agent → Member 4)

One file per run: `traces/<group>/<run_id>.jsonl` (group `investigate`, `compare/<comparison id>`, `smoke/<system>-<tag>` or `eval/<system>-<tag>`, set by `trace_group` in the config), one JSON object per line:
`{"run_id": "m042-r1", "t": 1.90, "type": "...", "data": {...}}`. `t` is seconds since the run started.

| `type` | Key `data` fields |
|---|---|
| `run_start` | `message_id`, `channel`, `config` |
| `guardrail` | `enabled`, `urls`, `phones`, `emails`, `notes` (`id`/`kind`/`text`), `masked`, `injection_detected` |
| `llm_call` | `role` (`investigator`, `investigator_json_fallback`, `reviewer`), `step`, `thought`, `requested`, `usage` |
| `tool_call` | `id` (evidence id, or null if refused/failed), `name`, `args`, `result`, `budget_left` |
| `review` | `round`, `approved`, `issues`, `layer` (`citations` or `llm`) |
| `error` | `where`, `error` |
| `final` | every run-result field |

**Evidence faithfulness** = share of findings whose `evidence` ids all appear in the trace.
**Tool-use score** = compare `tools_used` with the answer key's expected checks.
