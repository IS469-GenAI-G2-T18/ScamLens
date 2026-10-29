"""Thin wrapper around any OpenAI-compatible server (vLLM on the GPU cluster, Ollama, or a hosted API).

Share this with Member 3 so S1 and S2 call the exact same model with the same settings.
Tests swap it for tests/fake_llm.py, which has the same chat() method.
"""
from openai import AsyncOpenAI

from .config import AgentConfig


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
        return await self.client.chat.completions.create(**kwargs)
