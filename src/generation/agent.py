"""Legal assistant: LLM with native tool calling over the MCP tools.

Loop (no LangGraph, a plain and explicit tool-calling loop):

1. The LLM receives the question with the MCP tools bound (``bind_tools``).
   On the first round, the call to ``search_legal_articles`` is *forced*
   (``tool_choice``) so that every answer is grounded in retrieved articles.
2. Each tool call emitted by the LLM is executed on the MCP server and the
   result is sent back as a ``ToolMessage``.
3. The LLM may search again or read an article (``get_article``) and finally
   writes the answer. After ``max_tool_rounds`` rounds an answer is requested
   without tools.
4. Post-checks: cited articles are verified against the retrieved ones, and the
   "insufficient evidence" flag is computed from retrieval scores and the answer.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from src.config import Settings, get_settings
from src.generation.citations import CitationCheck, verify_citations
from src.generation.llm import get_chat_model
from src.generation.mcp_client import MCPToolClient, parse_tool_payload
from src.generation.language import detect_language
from src.generation.prompts import (
    build_system_prompt,
    final_answer_instruction,
    has_insufficient_marker,
    split_suggestions,
)

logger = logging.getLogger(__name__)

SEARCH_TOOL = "search_legal_articles"
HISTORY_TURNS = 2
HISTORY_ANSWER_CHARS = 800  # previous answers are truncated in the context
MAX_ARTICLE_CHARS = 1500  # article text sent to the LLM (the UI keeps the full text)
TOOL_SCHEMA_TOKENS = 350  # approximate cost of the two tool definitions
CHARS_PER_TOKEN = 3.0  # conservative estimate for French text
FALLBACK_ID = "app_search_"
EVIDENCE_CHECK_ID = "app_evidence_check_"


def _is_tool_choice_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(s in text for s in ("tool_use_failed", "did not call a tool", "tool_choice", "tool choice"))


class AssistantError(RuntimeError):
    pass


@dataclass
class AssistantAnswer:
    question: str
    answer: str
    sources: list[dict] = field(default_factory=list)  # articles returned by the tools
    tool_calls: list[dict] = field(default_factory=list)  # [{"name", "args"}]
    citation_check: CitationCheck = field(default_factory=CitationCheck)
    insufficient_evidence: bool = False
    insufficiency_reasons: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    language: str = "fr"  # language of the question, and of the answer
    suggestions: list[str] = field(default_factory=list)  # follow-up questions proposed by the model

    @property
    def contexts(self) -> list[str]:
        """Retrieved texts, as used by RAGAS."""
        return [f"{s['citation']}\n{s['text']}" for s in self.sources]

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "tool_calls": self.tool_calls,
            "cited_articles": self.citation_check.cited,
            "verified_citations": self.citation_check.verified,
            "unverified_citations": self.citation_check.unverified,
            "referenced_citations": self.citation_check.referenced,
            "insufficient_evidence": self.insufficient_evidence,
            "insufficiency_reasons": self.insufficiency_reasons,
            "latency_s": round(self.latency_s, 2),
            "language": self.language,
            "suggestions": self.suggestions,
        }


def _source_rank(source: dict) -> tuple:
    """Exact matches first, then by reranker score (or cosine score without reranker)."""
    relevance = source.get("rerank_score")
    if relevance is None:
        relevance = source.get("score", 0.0)
    return (source.get("match_type") != "exact", -relevance)


def _tool_message_to_text(msg: ToolMessage, already_sent: set[str] | None = None
                          ) -> tuple[ToolMessage, dict]:
    """Turn an MCP tool result into a compact JSON string for the LLM.

    The full payload (citations, scores, pages, URLs) is returned for the UI and
    the checks; the LLM only receives what it needs to answer and cite. Articles
    already sent earlier in the same question are not repeated. This keeps every
    request within small token budgets (e.g. Groq free tier: 7,000 tokens/min).
    """
    payload = parse_tool_payload(msg.content)
    text = json.dumps(_compact_for_llm(payload, already_sent), ensure_ascii=False)
    return ToolMessage(content=text, tool_call_id=msg.tool_call_id, name=msg.name), payload


def _compact_article(art: dict, already_sent: set[str] | None) -> dict:
    aid = str(art.get("article_id"))
    if already_sent is not None and aid in already_sent:
        return {"article": aid, "texte": "(déjà fourni plus haut)"}
    if already_sent is not None:
        already_sent.add(aid)
    text = art.get("text", "")
    if len(text) > MAX_ARTICLE_CHARS:
        text = text[:MAX_ARTICLE_CHARS] + " […]"
    out = {"article": aid, "statut": art.get("status", "en vigueur")}
    if art.get("note"):
        out["note"] = art["note"]
    hierarchy = art.get("hierarchy") or ""
    if hierarchy:
        out["rubrique"] = hierarchy.split(" > ")[-1][:120]
    out["texte"] = text
    return out


def _compact_for_llm(payload: dict, already_sent: set[str] | None = None) -> dict:
    if "error" in payload:
        return {"erreur": payload["error"]}
    if "articles" in payload:
        return {
            "pertinence_faible": bool(payload.get("evidence_is_weak")),
            "articles": [_compact_article(a, already_sent) for a in payload["articles"]],
        }
    if payload.get("found"):
        return {"article": _compact_article(payload["article"], already_sent)}
    if "found" in payload:
        return {"introuvable": payload.get("message") or payload.get("article_id")}
    return payload


def _estimate_tokens(messages: list[BaseMessage], with_tools: bool = True) -> int:
    chars = 0
    for m in messages:
        chars += len(m.content) if isinstance(m.content, str) else len(str(m.content))
        if isinstance(m, AIMessage) and m.tool_calls:
            chars += len(json.dumps([c["args"] for c in m.tool_calls], ensure_ascii=False)) + 40
    return int(chars / CHARS_PER_TOKEN) + (TOOL_SCHEMA_TOKENS if with_tools else 0)


def _is_rate_limit_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(s in text for s in ("rate_limit", "rate limit", "error code: 413", "error code: 429",
                                   "tokens per minute", "request too large"))


RATE_LIMIT_MESSAGE = (
    "Limite de l'API du modèle atteinte (offre gratuite Groq : environ 7 000 tokens par minute). "
    "Patientez une minute puis réessayez, posez une question plus ciblée, ou configurez un "
    "modèle/une offre avec une limite plus élevée (LLM_MODEL, LLM_MAX_INPUT_TOKENS)."
)


class LegalAssistant:
    def __init__(
        self,
        mcp_client: MCPToolClient,
        llm: BaseChatModel | None = None,
        settings: Settings | None = None,
    ):
        self.settings = settings or get_settings()
        self.mcp = mcp_client
        self.llm = llm or get_chat_model(self.settings)
        tools = self.mcp.tools
        if not any(t.name == SEARCH_TOOL for t in tools):
            raise AssistantError(f"L'outil MCP '{SEARCH_TOOL}' est indisponible.")
        self._llm_forced = self.llm.bind_tools(tools, tool_choice=SEARCH_TOOL)
        self._llm_auto = self.llm.bind_tools(tools)

    def _build_messages(self, question: str, history: list[tuple[str, str]] | None,
                        language: str = "fr") -> list[BaseMessage]:
        messages: list[BaseMessage] = [SystemMessage(build_system_prompt(language))]
        for user_msg, assistant_msg in (history or [])[-HISTORY_TURNS:]:
            if len(assistant_msg) > HISTORY_ANSWER_CHARS:
                assistant_msg = assistant_msg[:HISTORY_ANSWER_CHARS] + " […]"
            messages.append(HumanMessage(user_msg))
            messages.append(AIMessage(assistant_msg))
        messages.append(HumanMessage(question))
        return messages

    def ask(self, question: str, history: list[tuple[str, str]] | None = None,
            prior_sources: list[dict] | None = None) -> AssistantAnswer:
        """Answer ``question``.

        ``prior_sources``: articles retrieved in earlier turns of the conversation. A
        follow-up answer may legitimately cite them, so they count as verified.
        """
        question = (question or "").strip()
        if not question:
            raise ValueError("La question est vide.")
        start = time.perf_counter()
        language = detect_language(question)
        messages = self._build_messages(question, history, language)
        sources: dict[str, dict] = {}
        tool_calls: list[dict] = []
        weak_flags: list[bool] = []
        final: AIMessage | None = None
        sent_to_llm: set[str] = set()
        budget = self.settings.llm_max_input_tokens

        try:
            for round_idx in range(self.settings.max_tool_rounds):
                if round_idx == 0:
                    ai = self._first_round(messages, question)
                elif _estimate_tokens(messages) > budget:
                    logger.info("Budget de tokens atteint : réponse demandée sans nouvel outil.")
                    break
                else:
                    try:
                        ai = self._llm_auto.invoke(messages)
                    except Exception as exc:  # noqa: BLE001 - provider-specific error types
                        # A malformed tool call (Groq: 400 tool_use_failed) in a later round:
                        # the articles already retrieved are kept and a final answer is
                        # requested without tools, instead of failing the whole question.
                        if not _is_tool_choice_error(exc):
                            raise
                        logger.warning("Appel d'outil invalide au tour %d : réponse demandée sans outil.",
                                       round_idx + 1)
                        break
                messages.append(ai)
                if not ai.tool_calls:
                    final = ai
                    break
                for call in ai.tool_calls:
                    call = self._bounded_call(call)
                    tool_calls.append({"name": call["name"], "args": call["args"],
                                       "issued_by": "application" if call["id"].startswith(FALLBACK_ID)
                                       else "llm"})
                    raw = self.mcp.invoke_tool_call(call)
                    tool_msg, payload = _tool_message_to_text(raw, sent_to_llm)
                    messages.append(tool_msg)
                    self._collect_sources(payload, sources)
            if final is None:
                messages.append(HumanMessage(final_answer_instruction(language)))
                _fit_to_budget(messages, budget)
                final = self.llm.invoke(messages)
            if tool_calls:
                weak_flags.append(self._evidence_is_weak(self._evidence_query(question, language, tool_calls)))
        except Exception as exc:
            logger.exception("Échec de génération")
            if _is_rate_limit_error(exc):
                raise AssistantError(RATE_LIMIT_MESSAGE) from exc
            raise AssistantError(f"Erreur pendant la génération : {exc}") from exc

        answer_text = final.content if isinstance(final.content, str) else str(final.content)
        answer_text, suggestions = split_suggestions(answer_text)
        if (final.response_metadata or {}).get("finish_reason") == "length":
            answer_text = answer_text.rstrip() + (
                "\n\n_[Réponse tronquée : limite de longueur atteinte (LLM_MAX_OUTPUT_TOKENS). "
                "Posez une question plus ciblée pour obtenir le détail.]_"
            )
        result = AssistantAnswer(
            question=question,
            answer=answer_text.strip(),
            sources=sorted(sources.values(), key=_source_rank),
            tool_calls=tool_calls,
            language=language,
            suggestions=suggestions,
        )
        known = {**{str(s["article_id"]): s for s in (prior_sources or [])}, **sources}
        result.citation_check = verify_citations(
            result.answer, known.keys(), [src.get("text", "") for src in known.values()]
        )
        result.insufficiency_reasons = self._insufficiency_reasons(result, weak_flags)
        result.insufficient_evidence = bool(result.insufficiency_reasons)
        result.latency_s = time.perf_counter() - start
        return result

    def _bounded_call(self, call: dict) -> dict:
        """Cap the number of articles a search may return (token budget)."""
        if call["name"] == SEARCH_TOOL:
            args = dict(call["args"])
            try:
                args["top_k"] = max(1, min(int(args.get("top_k", self.settings.top_k)), self.settings.top_k))
            except (TypeError, ValueError):
                args["top_k"] = self.settings.top_k
            call = {**call, "args": args}
        return call

    def _first_round(self, messages: list[BaseMessage], question: str) -> AIMessage:
        """First round with the search tool forced.

        Some models reject or ignore a forced tool choice (e.g. Groq returns
        ``tool_use_failed`` for gpt-oss). In that case the application issues the
        same MCP search itself, so the answer is still grounded in retrieved articles.
        """
        try:
            ai: AIMessage = self._llm_forced.invoke(messages)
            if ai.tool_calls:
                return ai
            reason = "le modèle n'a pas appelé l'outil"
        except Exception as exc:  # noqa: BLE001 - provider-specific error types
            if not _is_tool_choice_error(exc):
                raise
            reason = f"tool_choice refusé par le fournisseur ({exc.__class__.__name__})"
        logger.warning("Recherche initiale lancée par l'application : %s", reason)
        return AIMessage(
            content="",
            tool_calls=[{"name": SEARCH_TOOL, "args": {"query": question},
                         "id": f"{FALLBACK_ID}0", "type": "tool_call"}],
        )

    @staticmethod
    def _evidence_query(question: str, language: str, tool_calls: list[dict]) -> str:
        """Query used for the relevance check.

        The corpus and the relevance threshold are French. English questions get
        reranker scores on the same scale as French ones (results/multilingual_retrieval.json),
        so the question itself is used. Arabic questions do not: the check uses the
        first search written by the model, which the prompt asks to be the full French
        translation of the question (no extra LLM call). Without one (application
        fallback search), the question itself.
        """
        if language in ("fr", "en"):
            return question
        for call in tool_calls:
            if call["name"] == SEARCH_TOOL and call.get("issued_by") == "llm" and call["args"].get("query"):
                return str(call["args"]["query"])
        return question

    def _evidence_is_weak(self, question: str) -> bool:
        """Relevance check on the user's *original* question.

        The relevance threshold was calibrated on full questions; the short keyword
        queries written by the LLM get much lower reranker scores even when the
        right article is found. This extra MCP search is used only for the check:
        its results are neither shown as sources nor sent to the model.
        """
        call = {"name": SEARCH_TOOL, "args": {"query": question},
                "id": f"{EVIDENCE_CHECK_ID}0", "type": "tool_call"}
        _, payload = _tool_message_to_text(self.mcp.invoke_tool_call(call))
        return bool(payload.get("evidence_is_weak", True))

    @staticmethod
    def _collect_sources(payload: dict, sources: dict[str, dict]) -> None:
        articles = payload.get("articles")
        if articles is None and payload.get("found"):
            articles = [payload["article"]]
        for art in articles or []:
            aid = str(art["article_id"])
            if aid not in sources or _source_rank(art) < _source_rank(sources[aid]):
                sources[aid] = art

    @staticmethod
    def _insufficiency_reasons(result: AssistantAnswer, weak_flags: list[bool]) -> list[str]:
        reasons = []
        if not result.sources:
            reasons.append("Aucun article n'a été retrouvé.")
        elif weak_flags and all(weak_flags):
            reasons.append("Aucun article du COC ne paraît vraiment pertinent pour cette question "
                           "(score de pertinence faible).")
        if has_insufficient_marker(result.answer):
            reasons.append("Le modèle indique que les documents ne suffisent pas pour répondre.")
        if not result.citation_check.verified and not has_insufficient_marker(result.answer):
            reasons.append("La réponse ne cite aucun article retrouvé.")
        if result.citation_check.unverified:
            reasons.append(
                "Articles cités mais non retrouvés par la recherche : "
                + ", ".join(result.citation_check.unverified)
            )
        return reasons


def _fit_to_budget(messages: list[BaseMessage], budget: int) -> None:
    """Shrink the context in place for the final (tool-less) call if needed:
    first drop the conversation history, then shorten the tool results."""
    if _estimate_tokens(messages, with_tools=False) <= budget:
        return
    # 1) drop history: everything between the system prompt and the current question
    first_human = next(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    current = next(i for i, m in enumerate(messages) if isinstance(m, AIMessage) and m.tool_calls) - 1
    if current > first_human:
        del messages[first_human:current]
    # 2) shorten tool results, largest first
    while _estimate_tokens(messages, with_tools=False) > budget:
        tools = [m for m in messages if isinstance(m, ToolMessage)]
        largest = max(tools, key=lambda m: len(m.content), default=None)
        if largest is None or len(largest.content) < 400:
            break
        largest.content = largest.content[: int(len(largest.content) * 0.7)] + " […]"
