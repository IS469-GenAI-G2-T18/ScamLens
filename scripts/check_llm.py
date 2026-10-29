"""Step 0 check: can we reach the LLM server, and does it do tool calling?

    python scripts/check_llm.py
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.config import AgentConfig
from agent.llm import LLM

WEATHER_TOOL = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


async def main():
    cfg = AgentConfig()
    llm = LLM(cfg)
    print(f"Server: {cfg.base_url}   Model: {cfg.model}")

    models = await llm.client.models.list()
    print("1. Reachable. Models served:", [m.id for m in models.data])

    r = await llm.chat([{"role": "user", "content": "Say hello in five words."}])
    print("2. Chat works:", r.choices[0].message.content)

    r = await llm.chat([{"role": "user", "content": "What's the weather in Singapore?"}], tools=[WEATHER_TOOL])
    tc = r.choices[0].message.tool_calls
    if tc:
        print("3. Tool calling works:", tc[0].function.name, tc[0].function.arguments)
    else:
        print("3. ⚠️  No tool call returned. Check vLLM was started with "
              "--enable-auto-tool-choice --tool-call-parser hermes. Reply was:", r.choices[0].message.content)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
