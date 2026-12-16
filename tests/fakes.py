"""Test doubles: a scripted tool-calling chat model and an in-memory MCP client."""
from __future__ import annotations

import json
from collections.abc import Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool


class ScriptedChatModel(BaseChatModel):
    """Returns AIMessages produced by ``script(messages, call_index)``.

    Records the ``tool_choice`` passed to ``bind_tools`` for each call.
    """

    script: Callable[[list[BaseMessage], int], AIMessage]
    calls: list = []
    tool_choices: list = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, tool_choice=None, **kwargs):
        parent = self

        class _Bound:
            def invoke(self_inner, messages, **kw):
                parent.tool_choices.append(tool_choice)
                return parent.invoke(messages)

        return _Bound()

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        idx = len(self.calls)
        self.calls.append(list(messages))
        return ChatResult(generations=[ChatGeneration(message=self.script(messages, idx))])


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def last_tool_payload(messages: list[BaseMessage]) -> dict:
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            return json.loads(m.content)
    return {}


class FakeMCPClient:
    """Mimics MCPToolClient with canned tool results."""

    def __init__(self, search_result: dict, articles: dict[str, dict] | None = None):
        self.search_result = search_result
        self.articles = articles or {}
        self.invocations: list[dict] = []
        self._tools = [
            StructuredTool.from_function(lambda query, top_k=5: None, name="search_legal_articles",
                                         description="search"),
            StructuredTool.from_function(lambda article_id: None, name="get_article",
                                         description="get"),
        ]

    @property
    def tools(self):
        return self._tools

    def invoke_tool_call(self, call: dict) -> ToolMessage:
        self.invocations.append(call)
        if call["name"] == "search_legal_articles":
            payload = self.search_result
        else:
            art = self.articles.get(call["args"]["article_id"])
            payload = {"found": bool(art), "article": art} if art else {"found": False}
        return ToolMessage(content=[{"type": "text", "text": json.dumps(payload)}],
                           tool_call_id=call["id"], name=call["name"])


def make_article(article_id: str, text: str, score: float = 0.87, rerank: float | None = 3.0,
                 match_type: str = "semantic") -> dict:
    return {
        "article_id": article_id,
        "score": score,
        "rerank_score": rerank,
        "text": text,
        "hierarchy": "LIVRE PREMIER",
        "page_start": 1,
        "page_end": 1,
        "status": "en vigueur",
        "note": None,
        "source": "test",
        "source_url": "",
        "match_type": match_type,
        "doc_type": "article",
        "citation": f"Article {article_id} du Code des obligations et des contrats (p. 1, test)",
    }
