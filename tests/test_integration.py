"""Integration tests on the real corpus, Qdrant index and MCP server.

Skipped when the corpus has not been built (`python scripts/build_index.py`).
Run only these with:  pytest -m integration
"""
import json

import pytest

from src.config import get_settings

settings = get_settings()
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not settings.chunks_path.exists()
                       or not (settings.qdrant_url or settings.qdrant_path.exists()),
                       reason="corpus/index absents : lancer scripts/build_index.py"),
]


def test_corpus_covers_every_article_number():
    report = json.loads((settings.processed_dir / "ingestion_report.json").read_text(encoding="utf-8"))
    assert report["missing_numbers"] == []
    assert report["articles_parsed"] >= 1400
    articles = {}
    with open(settings.articles_path, encoding="utf-8") as f:
        for line in f:
            a = json.loads(line)
            articles[a["article_id"]] = a
    assert "vingt ans révolus" in articles["7"]["text"]
    assert articles["453 bis"]["note"].startswith("ajouté par la loi n° 2000-57")
    assert articles["110"]["status"] == "abrogé"


@pytest.fixture
def retriever():
    from src.retrieval.retriever import LegalRetriever

    r = LegalRetriever(settings)
    yield r
    r.client.close()  # release the local Qdrant lock for the MCP server test


def test_semantic_retrieval_finds_relevant_articles(retriever):
    hits = retriever.search("À partir de quel âge devient-on majeur ?", k=5)
    assert "7" in [h.article_id for h in hits]
    assert not retriever.evidence_is_weak(hits)


def test_exact_reference_and_repealed_range(retriever):
    assert retriever.search("Que dit l'article 453 bis ?", k=3)[0].article_id == "453 bis"
    hit = retriever.get_article("690")
    assert hit.doc_type == "abrogation" and hit.article_id == "684-699"
    assert retriever.get_article("1633") is None
    long_article = retriever.get_article("403")  # split into several chunks
    assert long_article.text.count("Se prescrivent par une année") == 1


def test_out_of_scope_question_is_weak(retriever):
    hits = retriever.search("Quelle est la recette du couscous ?", k=5)
    assert retriever.evidence_is_weak(hits)


def test_mcp_server_tools_and_agent_loop():
    """Real MCP server over stdio + scripted LLM: the full tool-calling path."""
    from langchain_core.messages import AIMessage

    from src.generation.agent import LegalAssistant
    from src.generation.mcp_client import MCPToolClient
    from tests.fakes import ScriptedChatModel, last_tool_payload, tool_call

    with MCPToolClient() as client:
        assert {t.name for t in client.tools} == {"search_legal_articles", "get_article"}
        result = client.call_tool("search_legal_articles", {
            "query": "Quel est le délai de prescription de droit commun des actions nées d'une obligation ?",
            "top_k": 5})
        assert "402" in [a["article_id"] for a in result["articles"]]
        assert client.call_tool("get_article", {"article_id": "9999"})["found"] is False

        def script(messages, i):
            if i == 0:
                return tool_call("search_legal_articles", {"query": "définition du contrat de vente"})
            top = last_tool_payload(messages)["articles"][0]["article"]
            return AIMessage(content=f"Définition (article {top} du COC).")

        llm = ScriptedChatModel(script=script, calls=[], tool_choices=[])
        ans = LegalAssistant(client, llm=llm, settings=settings).ask("Qu'est-ce qu'une vente ?")
        assert ans.sources and ans.citation_check.verified
        assert ans.sources[0]["article_id"] == "564"
