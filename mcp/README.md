# ScamLens MCP tools (Member 2)

The real tool server, replacing `mock_tools/server.py`. Tool names, arguments and contract fields follow
`CONTRACTS.md` section 2, so the agent needs no code change. Every result has `"ok"`, plain-English `flags`
and a `risk` (`high`, `medium`, `low`, or `unknown` when a lookup failed or there's nothing to compare with).

| Tool | Arguments | What it finds |
|---|---|---|
| `check_link` | `url` | Follows short links by reading redirect headers only (no page is loaded), then for the real destination: official or not, look-alike of a brand (spelling, look-alike letters, punycode, brand name in an unofficial domain), domain age, known-bad link lists, mail server, first certificate date |
| `check_sender` | `sender`, `channel`, optional `claimed_org` | SMS sender IDs, phone numbers (country, mobile vs hotline, official contact, the organisation's real numbers) and email senders (display name vs address, free mail, look-alike domain) |
| `check_email_headers` | `headers` | SPF/DKIM/DMARC, From / Reply-To / Return-Path domains, brand claims from the wrong domain |
| `check_conversation` (extra) | `text` (a chat, one message per line) | Warning signs in the order they first appear (easy-money offer, move to Telegram, request for money, OTP or app install, pressure, secrecy), each with its line and a quote, and the scam pattern they match (job, investment, police impersonation, romance, phishing, malware, prize) |
| `check_qr` (extra) | `image` (path or base64) | Reads QR codes; links go through the link check, SGQR/PayNow codes show who the money goes to |
| `quick_score` | `text` | Fast first-opinion wording classifier (`scam_prob` in `[0, 1]`, `model`, `risk`, plain-English `signals`). Supports a fine-tuned HuggingFace transformer (`mcp/data/quick_score/hf_model/`), a portable TF-IDF + L2 Logistic Regression model (`mcp/data/quick_score/linear_model.json`), or the built-in calibrated linear classifier |
| `search_advisories` | `query`, `k` | Finds the official advisories (`data/advisories.csv`) that match a scam, by meaning and by keywords combined. Returns each advisory's summary, official advice, source link and 0-1 score, plus `match`: strong, weak or none. See "How search_advisories works" below |

Two extra fields help the agent go beyond a "scam / not scam" lookup:

- `official_contact` (in `check_link` and `check_sender`): the real websites, phone numbers and SMS sender names
  of the brand being imitated, plus where to report, so the verdict can tell the user who to contact instead.
  The numbers in `data/official_contacts.csv` are marked `verified=no` until someone checks them on each official site.
- `could_not_check` (in `check_link`, and `check_sender` for unknown numbers): lookups that failed or were skipped,
  so a gap is never read as "safe".

## How search_advisories works

**In one sentence:** it looks up which police advisory a suspicious message most resembles, and says how sure it is.

1. **A small library.** `data/advisories.csv` has one row per official advisory: `title`, `text` (how the scam works),
   `advice` (what to do), `advice_origin` (`source` if the advice is on the source page, `general` if it is general good
   practice, `partly`), `examples` (2-3 typical scam messages, separated by ` | `), `genuine_examples` (real, harmless
   messages on the same topic, e.g. a genuine "new payee added" bank alert), `source` link, `scam_type`, `date`.
2. **Passages.** Each advisory is searchable through its summary *and* each example message. A query that describes the
   scam matches the summary; a query that sounds like the scam message itself matches an example.
3. **Matching engines.**
   - *Vector store* (ChromaDB, `SCAMLENS_ADVISORY_SEARCH=chroma` or default): persistent vector database in `mcp/data/chroma_db/` indexed with `all-MiniLM-L6-v2` embeddings in cosine space.
   - *Meaning* (embedding): `all-MiniLM-L6-v2` turns text into numbers so that similar meanings sit close together, e.g. "parcel stuck, pay to release" matches "redelivery fee".
   - *Words* (keyword, TF-IDF): shared words count, rare ones like "SingPost" or "APK" count more.
   - *Hybrid* (default) merges meaning and keywords with reciprocal rank fusion.
4. **Agentic query rewriting on low confidence.** If a search yields low confidence (`match` is `weak` or `none`, or score < 0.45), the tool automatically strips conversational noise, expands domain scam terms, and runs a second pass. Results indicate `was_rewritten: true`, `rewritten_query`, and suggest refined search queries if confidence remains weak.
5. **How sure.** Each result has a `score` from 0 to 1, and the search returns `match` with `what_the_match_means`:
   `strong` (the message follows a known scam pattern: one warning sign, not proof), `weak` (search again with more
   specific words) or `none` (no advisory covers this, which does not mean safe). This is what lets the agent decide
   to retry, the "agentic" part of the RAG.
6. **Not fooled by genuine look-alikes.** A match measures similarity, not scamminess: a real bank alert is about the
   same topic as bank phishing. So the genuine examples are scored too. If the message is closer to a genuine example
   than to the scam passages, `match` is capped at `weak`, the result shows `closer_to_genuine`, and a `warning` tells
   the agent to rely on the link and sender checks.
7. **Fast and never breaks.** The server loads the model in the background when it starts, so the first search isn't slow.
   Without the model it falls back to keyword search and says so in `note`.

Settings: `SCAMLENS_ADVISORY_SEARCH` = `hybrid` (default), `embedding` or `keyword`; `SCAMLENS_EMBED_MODEL` to try another model.

**Measuring it:** `python eval_advisories.py` runs the 38 test queries in `data/advisory_eval.csv` (28 scams, 2 unrelated questions,
8 genuine messages) and prints for each method: hit@1, hit@3, MRR, *scam strong* (scam queries that got a strong
match) and *false strong* (genuine messages that got a strong match), plus the scores to set the thresholds in `advisories.py`.

Keyword search, measured in the sandbox (embedding and hybrid need the model, run them on a laptop):

| | hit@1 | hit@3 | false strong on genuine messages |
|---|---|---|---|
| summaries only | 89% | 100% | not measured |
| + scam example messages | 96% | 100% | 38% |
| + genuine look-alikes | 96% | 100% | 12% (1 of 8) |

**Known limits:** the summaries and examples are paraphrases written for this project, not quotes, and 2 of the 14
advisories come from news sites. The evaluation queries were written by the same person as the examples, so ask
someone else to add queries for a fairer number. Keyword search is English-only. The embedding thresholds
(0.55 / 0.35) are untuned until `eval_advisories.py` is run with the model.

To add an advisory, add a row to the CSV. Keep its examples different from the eval queries, or the numbers will be too good.

## Setup

From the project folder:

```bash
pip install -r mcp/requirements.txt
cd mcp && python -m pytest && cd ..   # offline tests, including a check against the mock's fields
```

Use it from the agent by adding this line to `.env`:

```
MCP_SERVER_CMD=python mcp/server.py
```

The server reads `.env` itself, because the agent starts it with a minimal environment. Put the
`SCAMLENS_*` settings below in `.env` too. Relative paths there are from the project folder.

## Live, record and replay

Internet lookups (redirects, domain registration dates via RDAP) go through `mcp/scamlens_tools/lookups.py`. Set `SCAMLENS_LOOKUP_MODE`:

- `live` (default): query the internet, for the demo.
- `record`: query live and save each answer to `mcp/data/lookup_snapshot.json` (or `SCAMLENS_SNAPSHOT`). Run this once over the whole test set.
- `replay`: read only the snapshot, for evaluation. Ages are measured from the recording date, so every run gives identical results.

## Known-bad link lists (optional keys)

Both are free. Without a key the result says `not checked` and everything else still works.

- `GOOGLE_SAFE_BROWSING_KEY`: from https://developers.google.com/safe-browsing/v4/get-started
- `URLHAUS_AUTH_KEY`: from https://auth.abuse.ch/

`SCAMLENS_BLOCKLISTS` sets how they are used, for the report's comparison:
`on` (default, our checks plus the lists), `off` (our checks only) or `only` (the lists only).

## Reference data to check before use

- `data/official_contacts.csv`: bank and government numbers and SMS sender names. These are filled in from memory and marked `verified=no`. Check each against the organisation's own website and the IMDA SMS Sender ID Registry, then set `verified=yes`.
- `data/brand_domains.csv`: official domains and brand keywords used for look-alike detection. Add any brand that appears in the test set.

## Note on the folder name

This folder is called `mcp`, like the `mcp` Python package. It has no `__init__.py`, so `import mcp`
still finds the installed package. Don't add an `__init__.py` here.
