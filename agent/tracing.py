"""Writes every step of a run to traces/<run_id>.jsonl (contract with Member 4).

One JSON object per line: {"run_id", "t", "type", "data"}.
Types: run_start, guardrail, llm_call, tool_call, review, final, error.
Each line is flushed immediately, so a crashed run still leaves a partial trace.
"""
import json
import time
from pathlib import Path


class Trace:
    def __init__(self, run_id: str, trace_dir: str, on_event=None):
        self.run_id = run_id
        self.on_event = on_event  # optional callback, e.g. live printing in the terminal
        self.path = Path(trace_dir) / f"{run_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("")
        self.events: list[dict] = []
        self._t0 = time.perf_counter()
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.llm_calls = 0

    def log(self, type_: str, **data) -> dict:
        event = {"run_id": self.run_id, "t": round(time.perf_counter() - self._t0, 3), "type": type_, "data": data}
        self.events.append(event)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        if self.on_event:
            self.on_event(json.loads(json.dumps(event, default=str)))
        return event

    def add_usage(self, usage) -> None:
        self.llm_calls += 1
        if usage is not None:
            self.prompt_tokens += usage.prompt_tokens or 0
            self.completion_tokens += usage.completion_tokens or 0

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self._t0


def load_trace(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
