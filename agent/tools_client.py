"""MCP client: starts the tool server, lists its tools, and calls them.

The agent never imports tool code directly. It only talks MCP, so swapping the mock
server for Member 2's real one is just a different command in AgentConfig.mcp_command.
"""
import asyncio
import json
from contextlib import AsyncExitStack
from datetime import timedelta

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .config import ROOT


def mcp_to_openai_tool(tool) -> dict:
    """MCP tool description -> the 'tools' format OpenAI-compatible LLM servers expect."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.inputSchema or {"type": "object", "properties": {}},
        },
    }


class ToolClient:
    def __init__(self, command: list[str], timeout_s: float = 20.0):
        self.command = command
        self.timeout_s = timeout_s
        self.tools = []
        self._stack: AsyncExitStack | None = None
        self.session: ClientSession | None = None

    async def __aenter__(self):
        self._stack = AsyncExitStack()
        params = StdioServerParameters(command=self.command[0], args=self.command[1:], cwd=str(ROOT))
        read, write = await self._stack.enter_async_context(stdio_client(params))
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        self.tools = (await self.session.list_tools()).tools
        return self

    async def __aexit__(self, *exc):
        await self._stack.aclose()

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.tools]

    def openai_tools(self, exclude: list[str] = ()) -> list[dict]:
        return [mcp_to_openai_tool(t) for t in self.tools if t.name not in exclude]

    async def call(self, name: str, args: dict) -> dict:
        """Always returns a dict with "ok". Tool problems become error results, never exceptions,
        so the agent can read what went wrong and carry on."""
        try:
            res = await asyncio.wait_for(
                self.session.call_tool(name, args, read_timeout_seconds=timedelta(seconds=self.timeout_s)),
                timeout=self.timeout_s + 5,
            )
        except asyncio.TimeoutError:
            return {"ok": False, "error": f"{name} timed out after {self.timeout_s}s"}
        except Exception as e:  # server crashed, bad arguments, etc.
            return {"ok": False, "error": f"{name} failed: {e}"}

        text = "".join(getattr(c, "text", "") for c in res.content)
        if res.isError:
            return {"ok": False, "error": text or f"{name} returned an error"}
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = {"text": text}
        if not isinstance(data, dict):
            data = {"result": data}
        data.setdefault("ok", True)
        return data
