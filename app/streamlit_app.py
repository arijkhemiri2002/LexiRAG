"""LexiRAG – Streamlit chat interface.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import atexit
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.generation.llm import llm_is_configured  # noqa: E402
from src.generation.mcp_client import MCPToolClient  # noqa: E402

st.set_page_config(page_title="LexiRAG – Droit tunisien des obligations", page_icon="⚖️", layout="wide")
settings = get_settings()


# --------------------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Démarrage du serveur MCP et chargement des modèles (≈ 30 s)…")
def get_mcp_client() -> MCPToolClient:
    client = MCPToolClient().start()
    atexit.register(client.close)
    return client


@st.cache_resource(show_spinner=False)
def get_assistant(_client: MCPToolClient):
    from src.generation.agent import LegalAssistant

    return LegalAssistant(_client, settings=settings)


def load_corpus_report() -> dict | None:
    path = settings.processed_dir / "ingestion_report.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


# --------------------------------------------------------------------------- rendering
def render_sources(sources: list[dict], cited: set[str]) -> None:
    if not sources:
        st.caption("Aucun article retrouvé.")
        return
    for s in sources:
        mark = "✅ cité" if s["article_id"] in cited else "· consulté"
        status = " — **abrogé**" if s.get("status") == "abrogé" else ""
        with st.expander(f"{mark} — {s['citation'].split(' (')[0]}{status}"):
            st.caption(s.get("hierarchy") or "")
            if s.get("note"):
                st.caption(f"Note : {s['note']}")
            st.markdown(f"> {s['text']}".replace("\n", "\n> "))
            score = f"similarité cosinus {s.get('score', 0):.3f}"
            if s.get("rerank_score") is not None:
                score += f" · score reranker {s['rerank_score']:.2f}"
            if s.get("match_type") == "exact":
                score = "correspondance exacte du numéro d'article"
            st.caption(f"{s['citation']} — {score}")
            if s.get("source_url"):
                st.caption(f"Source : {s['source_url']}")


def render_result(result: dict) -> None:
    if result.get("insufficient_evidence"):
        st.warning(
            "**Éléments insuffisants** — la réponse ne peut pas être pleinement fondée sur les "
            "documents disponibles.\n\n" + "\n".join(f"- {r}" for r in result.get("insufficiency_reasons", []))
        )
    if result.get("unverified_citations"):
        st.error("Citations non retrouvées dans les documents : "
                 + ", ".join(result["unverified_citations"]) + ". Vérifiez-les avant tout usage.")
    if result.get("referenced_citations"):
        st.info("Articles mentionnés par renvoi dans un article retrouvé (texte non consulté) : "
                + ", ".join(result["referenced_citations"]))
    cited = set(result.get("verified_citations", []))
    if cited:
        st.markdown("**Articles cités :** " + ", ".join(f"art. {a}" for a in result["verified_citations"]))
    with st.expander(f"📚 Articles retrouvés et extraits ({len(result.get('sources', []))})"):
        render_sources(result.get("sources", []), cited)
    if result.get("tool_calls"):
        with st.expander(f"🛠️ Appels d'outils MCP ({len(result['tool_calls'])})"):
            for call in result["tool_calls"]:
                st.code(f"{call['name']}({json.dumps(call['args'], ensure_ascii=False)})", language="python")
            st.caption(f"Temps de réponse : {result.get('latency_s', 0):.1f} s")


# --------------------------------------------------------------------------- sidebar
llm_ok, llm_msg = llm_is_configured(settings)
with st.sidebar:
    st.title("⚖️ LexiRAG")
    st.caption("Assistant juridique – Code des obligations et des contrats (Tunisie)")
    report = load_corpus_report()
    if report:
        st.markdown(
            f"**Corpus :** {report['articles_parsed']} articles, {report['chunks']} extraits indexés  \n"
            f"**Source :** édition officielle 2005 (PDF, {report['pdf_pages']} pages)"
        )
    else:
        st.error("Corpus non indexé : lancez `python scripts/build_index.py`.")
    st.markdown(f"**LLM :** {'✅ ' + llm_msg if llm_ok else '❌ ' + llm_msg}")
    search_only = st.toggle("Mode recherche seule (sans LLM)", value=not llm_ok, disabled=not llm_ok)
    if st.button("🗑️ Effacer la conversation"):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption(
        "Les réponses sont générées à partir des seuls articles retrouvés et ne constituent pas "
        "un avis juridique. Texte de référence : édition 2005 ; des modifications ultérieures "
        "peuvent exister."
    )

# --------------------------------------------------------------------------- chat
st.header("Posez votre question sur le droit tunisien des obligations et des contrats")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("result"):
            render_result(msg["result"])

question = st.chat_input("Ex. : Quel est le délai pour agir en garantie des vices cachés ?")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            client = get_mcp_client()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Impossible de démarrer le serveur MCP : {exc}")
            st.stop()

        if search_only:
            with st.spinner("Recherche dans le COC (outil MCP search_legal_articles)…"):
                payload = client.call_tool("search_legal_articles", {"query": question, "top_k": settings.top_k})
            content = ("_Mode recherche seule : aucune réponse générée. "
                       "Voici les articles les plus pertinents._")
            result = {
                "sources": payload.get("articles", []),
                "tool_calls": [{"name": "search_legal_articles", "args": {"query": question}}],
                "insufficient_evidence": payload.get("evidence_is_weak", True),
                "insufficiency_reasons": ["Les articles retrouvés semblent peu pertinents."]
                if payload.get("evidence_is_weak") else [],
            }
            if payload.get("error"):
                content = f"Erreur de l'outil : {payload['error']}"
        else:
            history, prior_sources = [], []
            msgs = st.session_state.messages[:-1]
            for u, a in zip(msgs[::2], msgs[1::2]):
                if u["role"] == "user" and a["role"] == "assistant" and (a.get("result") or {}).get("answer"):
                    history.append((u["content"], a["content"]))
                    prior_sources.extend(a["result"].get("sources", []))
            try:
                with st.spinner("Recherche des articles et rédaction de la réponse…"):
                    answer = get_assistant(client).ask(question, history=history,
                                                       prior_sources=prior_sources[-20:])
                content = answer.answer
                result = answer.to_dict()
            except Exception as exc:  # noqa: BLE001
                content = f"❌ Erreur : {exc}"
                result = None

        st.markdown(content)
        if result:
            render_result(result)
    st.session_state.messages.append({"role": "assistant", "content": content, "result": result})
