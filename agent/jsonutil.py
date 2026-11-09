"""Pull a JSON object out of an LLM reply that may include <think> blocks, ```json fences or chatter."""
import json
import re

THINK = re.compile(r"<think>.*?</think>", re.S | re.I)
# \' isn't a JSON escape, but some models (Llama 3.1) write it for quotes inside strings: "the name \'dbs\' is fake".
# Valid JSON never has \' outside an escaped backslash (\\'), so it's repaired before parsing. Repairing only after
# a failure isn't enough: the outer object would fail and the scan below would return an inner one instead.
BAD_QUOTE_ESCAPE = re.compile(r"(?<!\\)\\'")


def extract_json(text: str | None) -> dict | None:
    if not text:
        return None
    text = BAD_QUOTE_ESCAPE.sub("'", THINK.sub("", text)).strip()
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
