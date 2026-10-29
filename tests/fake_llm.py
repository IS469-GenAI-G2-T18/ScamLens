"""A scripted stand-in for the LLM, so the loop can be tested without a GPU.

Each script entry is one LLM reply, used in order:
    call("check_link", url="dbs-secure.co", thought="There's a link, check it first.")
    calls(("check_link", {...}), ("check_sender", {...}))     # several tool calls in one turn
    submit(risk="likely_scam", findings=[...])                # shortcut for submit_verdict
    text('{"issues": []}')                                    # plain text, e.g. a reviewer reply
"""
import itertools
import json

from openai.types.chat import ChatCompletion

_ids = itertools.count(1)


def _completion(content=None, tool_calls=None) -> ChatCompletion:
    return ChatCompletion.model_validate({
        "id": "fake", "object": "chat.completion", "created": 0, "model": "fake",
        "choices": [{
            "index": 0, "finish_reason": "tool_calls" if tool_calls else "stop",
            "message": {"role": "assistant", "content": content, "tool_calls": tool_calls},
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    })


def calls(*pairs, thought=None):
    return ("tools", thought, [(name, args) for name, args in pairs])


def call(name, thought=None, **args):
    return calls((name, args), thought=thought)


def submit(risk, findings=(), could_not_check=(), next_steps=("Do not click the link.",)):
    return call("submit_verdict", risk=risk, findings=list(findings),
                could_not_check=list(could_not_check), next_steps=list(next_steps))


def text(content):
    return ("text", content, None)


class ScriptedLLM:
    def __init__(self, script):
        self.script = list(script)
        self.requests = []  # every chat() call, so tests can inspect what the agent sent

    async def chat(self, messages, tools=None, tool_choice=None, temperature=None):
        self.requests.append({"messages": [dict(m) for m in messages], "tools": tools, "tool_choice": tool_choice})
        if not self.script:
            raise AssertionError("ScriptedLLM ran out of replies")
        kind, content, pairs = self.script.pop(0)
        if kind == "text":
            return _completion(content=content)
        tool_calls = [{"id": f"call_{next(_ids)}", "type": "function",
                       "function": {"name": n, "arguments": json.dumps(a)}} for n, a in pairs]
        return _completion(content=content, tool_calls=tool_calls)
