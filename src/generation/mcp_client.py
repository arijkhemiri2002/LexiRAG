"""Synchronous client for the LexiRAG MCP server.

The MCP Python SDK is asynchronous. Streamlit and the CLI are synchronous, so
this client runs one event loop in a background thread and keeps a single
stdio session open: the server process (and its embedding model) is started
once and reused for every question.

The MCP tools are converted into LangChain tools with ``langchain-mcp-adapters``
so that they can be bound to any LangChain chat model (``llm.bind_tools``).
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import threading
from contextlib import AsyncExitStack
from typing import Any

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.config import PROJECT_ROOT

logger = logging.getLogger(__name__)


class MCPClientError(RuntimeError):
    pass


def default_server_parameters() -> StdioServerParameters:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server.server"],
        cwd=str(PROJECT_ROOT),
        env=env,
    )


class MCPToolClient:
    """Keeps an MCP stdio session alive in a background event loop."""

    def __init__(self, server: StdioServerParameters | None = None, timeout: float = 120.0,
                 startup_timeout: float = 300.0):
        self.server = server or default_server_parameters()
        self.timeout = timeout
        self.startup_timeout = startup_timeout  # the server loads the embedding model first
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="mcp-client")
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None
        self._session: ClientSession | None = None
        self._tools: list[BaseTool] = []
        self._error: BaseException | None = None
        self._runner: asyncio.Future | None = None

    # -- lifecycle ---------------------------------------------------------
    def start(self) -> "MCPToolClient":
        self._thread.start()
        self._runner = asyncio.run_coroutine_threadsafe(self._run(), self._loop)
        if not self._ready.wait(self.startup_timeout):
            raise MCPClientError("Le serveur MCP n'a pas démarré à temps.")
        if self._error:
            raise MCPClientError(f"Échec de connexion au serveur MCP : {self._error}") from self._error
        return self

    async def _run(self) -> None:
        # Enter and exit the stdio/session contexts in the same task (anyio requirement).
        from langchain_mcp_adapters.tools import load_mcp_tools

        self._stop = asyncio.Event()
        try:
            async with AsyncExitStack() as stack:
                read, write = await stack.enter_async_context(stdio_client(self.server))
                session = await stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                self._session = session
                self._tools = await load_mcp_tools(session)
                logger.info("Outils MCP disponibles : %s", [t.name for t in self._tools])
                self._ready.set()
                await self._stop.wait()
        except BaseException as exc:  # noqa: BLE001 - surfaced to the caller
            self._error = exc
            self._ready.set()

    def close(self) -> None:
        if self._stop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._stop.set)
            if self._runner is not None:
                try:
                    self._runner.result(timeout=10)
                except Exception:  # noqa: BLE001
                    pass
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    def __enter__(self) -> "MCPToolClient":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()

    # -- tools -------------------------------------------------------------
    @property
    def tools(self) -> list[BaseTool]:
        return list(self._tools)

    def _submit(self, coro) -> Any:
        if self._session is None:
            raise MCPClientError("Session MCP non initialisée (appelez start()).")
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(self.timeout)

    def invoke_tool_call(self, tool_call: dict) -> ToolMessage:
        """Execute a LangChain ``ToolCall`` (from an AIMessage) through MCP."""
        tool = next((t for t in self._tools if t.name == tool_call["name"]), None)
        if tool is None:
            return ToolMessage(
                content=json.dumps({"error": f"Outil inconnu : {tool_call['name']}"}),
                tool_call_id=tool_call["id"],
                name=tool_call["name"],
                status="error",
            )
        return self._submit(tool.ainvoke(tool_call))

    def call_tool(self, name: str, arguments: dict) -> dict:
        """Call an MCP tool directly and return its JSON result as a dict."""
        result = self._submit(self._session.call_tool(name, arguments))
        if getattr(result, "structuredContent", None):
            sc = result.structuredContent
            return sc.get("result", sc) if isinstance(sc, dict) and set(sc) == {"result"} else sc
        texts = [c.text for c in result.content if getattr(c, "type", "") == "text"]
        return parse_tool_payload("\n".join(texts))


def parse_tool_payload(content: Any) -> dict:
    """Parse the JSON payload returned by a LexiRAG MCP tool (string or content blocks)."""
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        content = "\n".join(parts)
    try:
        data = json.loads(content)
        return data if isinstance(data, dict) else {"data": data}
    except (TypeError, json.JSONDecodeError):
        return {"raw": content}
