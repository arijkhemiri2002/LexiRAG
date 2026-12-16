"""Agent tool-calling loop, with a scripted LLM and a fake MCP client."""
from langchain_core.messages import AIMessage, ToolMessage

from src.config import Settings
import json

import pytest

from src.generation.agent import AssistantError, LegalAssistant
from tests.fakes import FakeMCPClient, ScriptedChatModel, last_tool_payload, make_article, tool_call

ART_7 = make_article("7", "Est majeur ... tout individu âgé de vingt ans révolus.")
SEARCH_OK = {"query": "q", "evidence_is_weak": False, "articles": [ART_7, make_article("5", "Sont incapables...")]}
SEARCH_WEAK = {"query": "q", "evidence_is_weak": True, "articles": [make_article("983", "khoulou", rerank=-2.5)]}


def _assistant(script, search_result, articles=None):
    llm = ScriptedChatModel(script=script, calls=[], tool_choices=[])
    mcp = FakeMCPClient(search_result, articles)
    return LegalAssistant(mcp, llm=llm, settings=Settings()), llm, mcp


def test_grounded_answer_with_verified_citation():
    def script(messages, i):
        if i == 0:
            return tool_call("search_legal_articles", {"query": "âge de la majorité"})
        payload = last_tool_payload(messages)
        aid = payload["articles"][0]["article"]
        return AIMessage(content=f"La majorité est fixée à vingt ans révolus (article {aid} du COC).")

    assistant, llm, mcp = _assistant(script, SEARCH_OK)
    ans = assistant.ask("À quel âge est-on majeur ?")

    # last MCP call: application-side relevance check on the original question
    assert mcp.invocations[-1]["args"] == {"query": "À quel âge est-on majeur ?"}
    assert mcp.invocations[-1]["id"].startswith("app_evidence_check_")
    assert [c["name"] for c in ans.tool_calls] == ["search_legal_articles"]  # check not listed

    assert llm.tool_choices[0] == "search_legal_articles"  # first round forces the MCP tool
    assert mcp.invocations[0]["args"] == {"query": "âge de la majorité", "top_k": 5}
    # the tool result was sent back to the LLM as a ToolMessage with string content
    tool_msgs = [m for m in llm.calls[1] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1 and isinstance(tool_msgs[0].content, str)
    assert ans.citation_check.verified == ["7"]
    assert not ans.insufficient_evidence
    assert [s["article_id"] for s in ans.sources] == ["7", "5"]
    assert ans.contexts[0].startswith("Article 7 du Code")


def test_multi_round_get_article_then_answer():
    def script(messages, i):
        if i == 0:
            return tool_call("search_legal_articles", {"query": "majorité"})
        if i == 1:
            return tool_call("get_article", {"article_id": "8"}, call_id="call_2")
        return AIMessage(content="Réponse (article 7 du COC, article 8 du COC).")

    art8 = make_article("8", "Le mineur au-dessus de treize ans...", match_type="exact")
    assistant, llm, mcp = _assistant(script, SEARCH_OK, {"8": art8})
    ans = assistant.ask("question")
    assert [c["name"] for c in ans.tool_calls] == ["search_legal_articles", "get_article"]
    assert llm.tool_choices[1] is None  # later rounds: the model decides
    assert set(ans.citation_check.verified) == {"7", "8"}


def test_hallucinated_citation_is_flagged():
    def script(messages, i):
        if i == 0:
            return tool_call("search_legal_articles", {"query": "majorité"})
        return AIMessage(content="Voir l'article 7 du COC et l'article 1200 du COC.")

    assistant, _, _ = _assistant(script, SEARCH_OK)
    ans = assistant.ask("question")
    assert ans.citation_check.unverified == ["1200"]
    assert ans.insufficient_evidence
    assert any("1200" in r for r in ans.insufficiency_reasons)


def test_out_of_scope_question_is_flagged_insufficient():
    def script(messages, i):
        if i == 0:
            return tool_call("search_legal_articles", {"query": "peine vol"})
        return AIMessage(content="Informations insuffisantes : le COC ne traite pas du droit pénal.")

    assistant, _, _ = _assistant(script, SEARCH_WEAK)
    ans = assistant.ask("Quelle est la peine pour un vol ?")
    assert ans.insufficient_evidence
    assert len(ans.insufficiency_reasons) >= 2  # weak scores + model's own statement


def test_tool_loop_is_bounded():
    def script(messages, i):
        if any("Rédige maintenant" in str(m.content) for m in messages):
            return AIMessage(content="Réponse finale (article 7 du COC).")
        return tool_call("search_legal_articles", {"query": f"r{i}"}, call_id=f"c{i}")

    assistant, _, mcp = _assistant(script, SEARCH_OK)
    ans = assistant.ask("question")
    llm_calls = [c for c in mcp.invocations if not c["id"].startswith("app_evidence_check_")]
    assert len(llm_calls) == assistant.settings.max_tool_rounds
    assert ans.answer == "Réponse finale (article 7 du COC)."


def test_fallback_search_when_provider_rejects_forced_tool_choice():
    """Some models (e.g. gpt-oss on Groq) reject tool_choice: the app runs the search."""
    def script(messages, i):
        if i == 0:
            raise RuntimeError("Error code: 400 - tool_use_failed: Tool choice is required, "
                               "but model did not call a tool")
        return AIMessage(content="La majorité est à vingt ans (article 7 du COC).")

    assistant, _, mcp = _assistant(script, SEARCH_OK)
    ans = assistant.ask("À quel âge est-on majeur ?")
    assert ans.tool_calls[0] == {"name": "search_legal_articles",
                                 "args": {"query": "À quel âge est-on majeur ?", "top_k": 5},
                                 "issued_by": "application"}
    assert ans.citation_check.verified == ["7"]
    assert not ans.insufficient_evidence


def test_malformed_tool_call_in_later_round_still_gives_an_answer():
    """Seen with qwen on Groq: a later round emits an invalid tool call (400 tool_use_failed).
    The articles already retrieved are kept and a final answer is requested without tools."""
    def script(messages, i):
        if i == 0:
            return tool_call("search_legal_articles", {"query": "majorité"})
        if i == 1:
            raise RuntimeError("Error code: 400 - {'error': {'message': \"tool call validation failed: "
                               "parameters for tool search_legal_articles did not match schema\", "
                               "'code': 'tool_use_failed'}}")
        return AIMessage(content="La majorité est à vingt ans (article 7 du COC).")

    assistant, llm, _ = _assistant(script, SEARCH_OK)
    ans = assistant.ask("À quel âge est-on majeur ?")
    assert ans.answer == "La majorité est à vingt ans (article 7 du COC)."
    assert ans.citation_check.verified == ["7"]
    assert len(llm.calls) == 3  # forced search, failed round, final answer without tools


def test_unrelated_provider_error_is_not_hidden():
    def script(messages, i):
        raise RuntimeError("Error code: 401 - invalid api key")

    assistant, _, _ = _assistant(script, SEARCH_OK)
    with pytest.raises(AssistantError, match="401"):
        assistant.ask("question")


def test_tool_payload_sent_to_llm_is_compact_and_not_repeated():
    long_text = "x" * 5000
    big = {"query": "q", "evidence_is_weak": False,
           "articles": [make_article("7", long_text), make_article("5", "Sont incapables...")]}

    def script(messages, i):
        if i == 0:
            return tool_call("search_legal_articles", {"query": "a", "top_k": 50})
        if i == 1:
            return tool_call("search_legal_articles", {"query": "b"}, call_id="call_2")
        return AIMessage(content="Réponse (article 7 du COC).")

    assistant, llm, mcp = _assistant(script, big)
    ans = assistant.ask("question")
    assert mcp.invocations[0]["args"]["top_k"] == assistant.settings.top_k  # capped
    tool_msgs = [m for m in llm.calls[-1] if isinstance(m, ToolMessage)]
    first, second = (json.loads(m.content) for m in tool_msgs)
    art = first["articles"][0]
    assert set(art) <= {"article", "statut", "note", "rubrique", "texte"}  # no URLs, scores, citations
    assert len(art["texte"]) < 1600  # long text truncated for the LLM...
    assert len(ans.sources[0]["text"]) == 5000  # ...but kept in full for the UI
    assert second["articles"][0]["texte"] == "(déjà fourni plus haut)"


def test_rate_limit_error_gives_clear_message():
    def script(messages, i):
        raise RuntimeError("Error code: 413 - Request too large ... tokens per minute (TPM): Limit 7000")

    assistant, _, _ = _assistant(script, SEARCH_OK)
    with pytest.raises(AssistantError, match="Patientez une minute"):
        assistant.ask("question")


def test_final_call_fits_token_budget():
    from langchain_core.messages import HumanMessage
    from src.generation.agent import _estimate_tokens

    big = {"query": "q", "evidence_is_weak": False,
           "articles": [make_article(str(i), "mot " * 400) for i in range(1, 6)]}

    def script(messages, i):
        if any("Rédige maintenant" in str(m.content) for m in messages):
            assert _estimate_tokens(messages, with_tools=False) <= 1500
            return AIMessage(content="Réponse (article 1 du COC).")
        return tool_call("search_legal_articles", {"query": f"r{i}"}, call_id=f"c{i}")

    llm = ScriptedChatModel(script=script, calls=[], tool_choices=[])
    settings = Settings(llm_max_input_tokens=1500)
    assistant = LegalAssistant(FakeMCPClient(big), llm=llm, settings=settings)
    history = [("question précédente", "réponse précédente " * 100)]
    ans = assistant.ask("question", history=history)
    assert ans.answer == "Réponse (article 1 du COC)."
    assert not any(isinstance(m, HumanMessage) and m.content == "question précédente" for m in llm.calls[-1])


def test_follow_up_may_cite_articles_from_previous_turns():
    def script(messages, i):
        if i == 0:
            return tool_call("search_legal_articles", {"query": "suite"})
        return AIMessage(content="Comme vu plus haut (article 630 du COC) et (article 7 du COC).")

    assistant, _, _ = _assistant(script, SEARCH_OK)
    ans = assistant.ask("Et ensuite ?", history=[("q1", "r1 (article 630 du COC)")],
                        prior_sources=[make_article("630", "La garantie est due de plein droit.")])
    assert set(ans.citation_check.verified) == {"630", "7"}
    assert ans.citation_check.unverified == []
    assert [s["article_id"] for s in ans.sources] == ["7", "5"]  # only this turn's sources are listed
