"""Pull a JSON object out of an LLM reply that may include <think> blocks, ```json fences or chatter."""
import json
import re

THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def extract_json(text: str | None) -> dict | None:
    if not text:
        return None
    text = THINK.sub("", text).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None
