"""Streamlit UI smoke test (search-only mode, no LLM key needed).

Uses Streamlit's AppTest to run the real script with the real MCP server.
"""
import pytest

from src.config import PROJECT_ROOT, get_settings

settings = get_settings()
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not settings.chunks_path.exists(), reason="corpus absent"),
]


@pytest.fixture
def mcp_clients(monkeypatch):
    """Track MCP clients started by the app and close them afterwards: the cached
    server subprocess would otherwise keep the local Qdrant storage locked."""
    import streamlit as st

    from src.generation.mcp_client import MCPToolClient

    started = []
    original_start = MCPToolClient.start

    def tracking_start(self):
        started.append(self)
        return original_start(self)

    monkeypatch.setattr(MCPToolClient, "start", tracking_start)
    yield started
    for client in started:
        client.close()
    st.cache_resource.clear()


def test_chat_search_only_mode(monkeypatch, mcp_clients):
    from streamlit.testing.v1 import AppTest

    # force the no-LLM path regardless of the local .env
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "")
    at = AppTest.from_file(str(PROJECT_ROOT / "app/streamlit_app.py"), default_timeout=300)
    at.run()
    assert not at.exception
    assert "❌" in "".join(m.value for m in at.sidebar.markdown)  # LLM reported as missing

    at.chat_input[0].set_value("Quel est le délai de prescription de droit commun ?").run()
    assert not at.exception
    texts = " ".join(m.value for m in at.markdown)
    assert "Mode recherche seule" in texts
    expander_labels = " ".join(e.label for e in at.expander)
    assert "Articles retrouvés et extraits" in expander_labels
    assert "du Code des obligations et des contrats" in expander_labels  # one expander per article
    assert len(at.session_state["messages"]) == 2  # history kept

    at.chat_input[0].set_value("Quelle est la recette du couscous ?").run()
    assert not at.exception
    assert any("insuffisants" in w.value for w in at.warning)
    assert len(at.session_state["messages"]) == 4
