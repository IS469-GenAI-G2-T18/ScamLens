"""Thin wrapper around any OpenAI-compatible server (vLLM on the GPU cluster, Ollama, or a hosted API).

Share this with Member 3 so S1 and S2 call the exact same model with the same settings.
Tests swap it for tests/fake_llm.py, which has the same chat() method.
"""
from openai import AsyncOpenAI, OpenAI

from .config import AgentConfig


def list_models(base_url: str, api_key: str, timeout_s: float = 3) -> list[dict]:
    """What the server offers: [{"id", "parent"}]. vLLM sets parent on fine-tuned adapters; base models have None."""
    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0)
    return [{"id": m.id, "parent": getattr(m, "parent", None)} for m in client.models.list().data]


class LLM:
    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.client = AsyncOpenAI(base_url=cfg.base_url, api_key=cfg.api_key, timeout=cfg.llm_timeout_s)

    async def chat(self, messages: list[dict], tools: list[dict] | None = None,
                   tool_choice: str | dict | None = None, temperature: float | None = None):
        kwargs = dict(
            model=self.cfg.model,
            messages=messages,
            temperature=self.cfg.temperature if temperature is None else temperature,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        if self.cfg.seed is not None:
            kwargs["seed"] = self.cfg.seed
        if self.cfg.chat_template_kwargs:  # only when set, because hosted APIs refuse fields they don't know
            kwargs["extra_body"] = {"chat_template_kwargs": self.cfg.chat_template_kwargs}
        return await self.client.chat.completions.create(**kwargs)
