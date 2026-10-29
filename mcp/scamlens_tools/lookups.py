"""Internet lookups with a record/replay snapshot.

Every live lookup (redirects, domain age) goes through `lookup()`, so the same
code works in three modes, set with the SCAMLENS_LOOKUP_MODE environment variable:

  live    query the internet every time (default; used for the demo)
  record  query live and save each answer into the snapshot file
  replay  read only from the snapshot; nothing touches the internet (used for evaluation)

Replay mode also freezes "today" to the date the snapshot was recorded, so a
domain that was 3 days old when recorded stays 3 days old in every run.
"""
from __future__ import annotations

import json
import os
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

_DEFAULT_SNAPSHOT = Path(__file__).resolve().parent.parent / "data" / "lookup_snapshot.json"
_lock = threading.Lock()
_cache: dict[str, Any] | None = None
_cache_path: Path | None = None


def mode() -> str:
    return os.getenv("SCAMLENS_LOOKUP_MODE", "live").lower()


def snapshot_path() -> Path:
    return Path(os.getenv("SCAMLENS_SNAPSHOT", str(_DEFAULT_SNAPSHOT)))


def _load() -> dict[str, Any]:
    global _cache, _cache_path
    path = snapshot_path()
    if _cache is None or _cache_path != path:
        if path.exists():
            _cache = json.loads(path.read_text(encoding="utf-8"))
        else:
            _cache = {"recorded_at": None, "entries": {}}
        _cache_path = path
    return _cache


def _save() -> None:
    path = snapshot_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_cache, indent=2, sort_keys=True), encoding="utf-8")


def today() -> date:
    """The date ages are measured from: the recording date in replay mode, else today."""
    if mode() == "replay":
        recorded = _load().get("recorded_at")
        if recorded:
            return date.fromisoformat(recorded[:10])
    return datetime.now(timezone.utc).date()


def lookup(kind: str, key: str, fetch: Callable[[], Any]) -> Any:
    """Return the answer for (kind, key), or None if it is unknown.

    `fetch` is only called in live/record mode. Any error inside it becomes None,
    so a failed lookup is reported as "unknown" instead of crashing the agent.
    """
    entry_key = f"{kind}:{key}"
    with _lock:
        if mode() == "replay":
            return _load()["entries"].get(entry_key)

    try:
        value = fetch()
    except Exception:  # network errors, timeouts, bad responses
        value = None

    if mode() == "record" and value is not None:
        with _lock:
            snap = _load()
            snap["entries"][entry_key] = value
            snap["recorded_at"] = datetime.now(timezone.utc).date().isoformat()
            _save()
    return value


def reset_cache() -> None:
    """Forget the loaded snapshot (used by tests when switching files)."""
    global _cache, _cache_path
    _cache = None
    _cache_path = None
