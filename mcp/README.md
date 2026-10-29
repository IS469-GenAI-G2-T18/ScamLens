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
| `search_advisories` | as in the contract | **Still the mock version** (Member 3). Replace it in `server.py` when the real one is ready |

Two extra fields help the agent go beyond a "scam / not scam" lookup:

- `official_contact` (in `check_link` and `check_sender`): the real websites, phone numbers and SMS sender names
  of the brand being imitated, plus where to report, so the verdict can tell the user who to contact instead.
  The numbers in `data/official_contacts.csv` are marked `verified=no` until someone checks them on each official site.
- `could_not_check` (in `check_link`, and `check_sender` for unknown numbers): lookups that failed or were skipped,
  so a gap is never read as "safe".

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
