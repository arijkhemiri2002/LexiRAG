"""LexiRAG – Streamlit chat interface.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import atexit
import html
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402
from src.conversations import ConversationStore  # noqa: E402
from src.generation.language import detect_language, is_rtl  # noqa: E402
from src.generation.llm import llm_is_configured  # noqa: E402
from src.generation.mcp_client import MCPToolClient  # noqa: E402

st.set_page_config(page_title="LexiRAG – Droit tunisien des obligations", page_icon="⚖️",
                   layout="centered", initial_sidebar_state="expanded")
settings = get_settings()
st.markdown(f"<style>{(Path(__file__).parent / 'style.css').read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True)

USER_AVATAR = ":material/person:"
ASSISTANT_AVATAR = ":material/balance:"
EXAMPLES = [
    "Quel est le délai pour agir en garantie des vices cachés ?",
    "À quel âge devient-on majeur selon le COC ?",
    "Quel est le délai de prescription de droit commun ?",
    "Que dit l'article 690 du COC ?",
]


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


def esc(text) -> str:
    return html.escape(str(text or ""))


# --------------------------------------------------------------------------- rendering
def render_text(text: str, language: str, key: str) -> None:
    """Message text; Arabic is laid out right-to-left (see .st-key-rtl_* in style.css)."""
    if is_rtl(language):
        with st.container(key=f"rtl_{key}"):
            st.markdown(text)
    else:
        st.markdown(text)


def message_language(msg: dict) -> str:
    if msg["role"] == "assistant":
        return (msg.get("result") or {}).get("language", "fr")  # older conversations: French
    return detect_language(msg["content"])


def render_suggestions(result: dict) -> None:
    """Follow-up questions proposed after the last answer; a click asks the question."""
    suggestions = result.get("suggestions") or []
    if not suggestions:
        return
    rtl = is_rtl(result.get("language"))
    st.markdown('<div class="lx-section-label">Questions suggérées</div>', unsafe_allow_html=True)
    with st.container(key="rtl_suggestions" if rtl else "suggestions"):
        for i, suggestion in enumerate(suggestions):
            if st.button(suggestion, key=f"suggestion_{i}", icon=":material/subdirectory_arrow_right:",
                         use_container_width=True):
                st.session_state.pending_question = suggestion
                st.rerun()


def render_sources(sources: list[dict], cited: set[str]) -> None:
    if not sources:
        st.caption("Aucun article retrouvé.")
        return
    for s in sources:
        repealed = s.get("status") == "abrogé"
        label = s["citation"].split(" (")[0] + (" — abrogé" if repealed else "")
        icon = ":material/check_circle:" if s["article_id"] in cited else ":material/article:"
        with st.expander(f"{icon} {label}"):
            crumbs = [c.strip() for c in (s.get("hierarchy") or "").split(">") if c.strip()]
            if crumbs:
                st.markdown('<div class="lx-crumbs">' + "".join(f"<span>{esc(c)}</span>" for c in crumbs)
                            + "</div>", unsafe_allow_html=True)
            if s.get("note"):
                st.caption(f"Note : {s['note']}")
            st.markdown(f'<div class="lx-quote{" repealed" if repealed else ""}">{esc(s["text"])}</div>',
                        unsafe_allow_html=True)
            if s.get("match_type") == "exact":
                score = "correspondance exacte du numéro d'article"
            else:
                score = f"similarité {s.get('score', 0):.3f}"
                if s.get("rerank_score") is not None:
                    score += f" · reranker {s['rerank_score']:.2f}"
            link = f' · <a href="{esc(s["source_url"])}" target="_blank">source</a>' if s.get("source_url") else ""
            st.markdown(f'<div class="lx-meta">{esc(s["citation"])} — {esc(score)}{link}</div>',
                        unsafe_allow_html=True)


def chip(kind: str, text: str) -> str:
    return f'<span class="lx-chip {kind}">{esc(text)}</span>'


def render_result(result: dict) -> None:
    n_sources = len(result.get("sources", []))
    verified = result.get("verified_citations", [])
    if result.get("insufficient_evidence"):
        chips = [chip("warn", "⚠ Éléments insuffisants")]
    elif result.get("answer"):
        chips = [chip("ok", "✓ Réponse fondée sur le COC")]
    else:  # search-only mode: no generated answer
        chips = [chip("ok", "✓ Articles pertinents trouvés")]
    if verified:
        chips.append(chip("info", f"{len(verified)} citation(s) vérifiée(s)"))
    if result.get("unverified_citations"):
        chips.append(chip("bad", f"{len(result['unverified_citations'])} citation(s) non vérifiée(s)"))
    chips.append(chip("muted", f"{n_sources} article(s) consulté(s)"))
    if result.get("latency_s"):
        chips.append(chip("muted", f"{result['latency_s']:.1f} s"))
    st.markdown('<div class="lx-chips">' + "".join(chips) + "</div>", unsafe_allow_html=True)

    if result.get("insufficient_evidence"):
        st.warning(
            "**Éléments insuffisants** — la réponse ne peut pas être pleinement fondée sur les "
            "documents disponibles.\n\n" + "\n".join(f"- {r}" for r in result.get("insufficiency_reasons", [])),
            icon=":material/warning:",
        )
    if result.get("unverified_citations"):
        st.error("Citations non retrouvées dans les documents : "
                 + ", ".join(result["unverified_citations"]) + ". Vérifiez-les avant tout usage.",
                 icon=":material/error:")
    if result.get("referenced_citations"):
        st.info("Articles mentionnés par renvoi dans un article retrouvé (texte non consulté) : "
                + ", ".join(result["referenced_citations"]), icon=":material/link:")

    with st.expander(f":material/menu_book: Articles retrouvés et extraits ({n_sources})"):
        render_sources(result.get("sources", []), set(verified))
    if result.get("tool_calls"):
        with st.expander(f":material/build: Appels d'outils MCP ({len(result['tool_calls'])})"):
            for call in result["tool_calls"]:
                st.code(f"{call['name']}({json.dumps(call['args'], ensure_ascii=False)})", language="python")


# --------------------------------------------------------------------------- conversations
store = ConversationStore(settings.conversations_dir)


def open_conversation(conv: dict) -> None:
    st.session_state.conv = conv
    st.session_state.messages = conv["messages"]  # same list: appending updates the conversation


if "conv" not in st.session_state:
    open_conversation(store.new())


def render_history() -> None:
    st.markdown('<div class="lx-section-label">Conversations</div>', unsafe_allow_html=True)
    if st.button("Nouvelle conversation", icon=":material/add:", use_container_width=True, type="primary"):
        open_conversation(store.new())
        st.rerun()
    current = st.session_state.conv["id"]
    saved = store.list()
    with st.container(key="history"):
        if not saved:
            st.caption("Aucune conversation enregistrée.")
        for conv in saved:
            when = conv["updated_at"][:16].replace("T", " ")
            label = f"{conv['title']}  \n:gray[{when} · {conv['n_messages'] // 2} question(s)]"
            if st.button(label, key=f"conv_{conv['id']}", use_container_width=True,
                         type="primary" if conv["id"] == current else "secondary"):
                loaded = store.load(conv["id"])
                if loaded:
                    open_conversation(loaded)
                st.rerun()
    if st.session_state.messages:
        with st.container(key="danger"):
            if st.button("Supprimer la conversation", icon=":material/delete:", type="tertiary"):
                store.delete(current)
                open_conversation(store.new())
                st.rerun()


# --------------------------------------------------------------------------- sidebar
llm_ok, llm_msg = llm_is_configured(settings)
report = load_corpus_report()
with st.sidebar:
    st.markdown(
        '<div class="lx-brand"><div class="lx-logo">⚖</div><div><b>LexiRAG</b>'
        "<small>Code des obligations et des contrats</small></div></div>",
        unsafe_allow_html=True,
    )
    status = (f'<span class="lx-dot on"></span><div><b>LLM connecté</b><small>{esc(llm_msg)}</small></div>'
              if llm_ok else
              f'<span class="lx-dot off"></span><div><b>LLM non configuré</b><small>{esc(llm_msg)}</small></div>')
    st.markdown(f'<div class="lx-status">{status}</div>', unsafe_allow_html=True)
    if not report:
        st.error("Corpus non indexé : lancez `python scripts/build_index.py`.")
    search_only = st.toggle("Mode recherche seule", value=not llm_ok, disabled=not llm_ok,
                            help="Affiche les articles pertinents sans générer de réponse.")
    st.divider()
    render_history()
    st.divider()
    st.markdown(
        '<div class="lx-disclaimer">Les réponses sont générées à partir des seuls articles retrouvés '
        "et ne constituent pas un avis juridique. Texte de référence : édition 2005 ; des "
        "modifications ultérieures peuvent exister.</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- answering
def build_memory() -> tuple[list[tuple[str, str]], list[dict]]:
    """Earlier exchanges of this conversation and the sources they used."""
    history, prior_sources = [], []
    msgs = st.session_state.messages[:-1]
    for u, a in zip(msgs[::2], msgs[1::2]):
        if u["role"] == "user" and a["role"] == "assistant" and (a.get("result") or {}).get("answer"):
            history.append((u["content"], a["content"]))
            prior_sources.extend(a["result"].get("sources", []))
    return history, prior_sources


def answer(question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=USER_AVATAR):
        render_text(question, detect_language(question), "pending_question")

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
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
            history, prior_sources = build_memory()
            try:
                with st.spinner("Recherche des articles et rédaction de la réponse…"):
                    reply = get_assistant(client).ask(question, history=history,
                                                      prior_sources=prior_sources[-20:])
                content = reply.answer
                result = reply.to_dict()
            except Exception as exc:  # noqa: BLE001
                content = f"Erreur : {exc}"
                result = None

        render_text(content, (result or {}).get("language", "fr"), "pending_answer")
        if result:
            render_result(result)
    st.session_state.messages.append({"role": "assistant", "content": content, "result": result})
    store.save(st.session_state.conv)
    st.rerun()  # refresh the sidebar list (title, date, count)


# --------------------------------------------------------------------------- main area
messages = st.session_state.messages
if not messages:
    stats = ""
    if report:
        stats = (
            '<div class="lx-stats">'
            f'<div class="lx-stat"><b>{report["articles_parsed"]:,}</b><span>articles</span></div>'
            f'<div class="lx-stat"><b>{report["chunks"]:,}</b><span>extraits indexés</span></div>'
            f'<div class="lx-stat"><b>{report["pdf_pages"]}</b><span>pages sources</span></div>'
            "</div>"
        ).replace(",", " ")
    st.markdown(
        '<div class="lx-hero"><div class="lx-eyebrow">Droit tunisien · COC · édition 2005</div>'
        "<h1>Assistant juridique</h1>"
        "<p>Posez une question sur le Code des obligations et des contrats. Chaque réponse "
        "s'appuie sur les articles retrouvés, avec des citations vérifiées.</p>"
        f"{stats}</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="lx-section-label">Exemples de questions</div>', unsafe_allow_html=True)
    with st.container(key="examples"):
        cols = st.columns(2)
        for i, example in enumerate(EXAMPLES):
            if cols[i % 2].button(example, key=f"example_{i}", use_container_width=True):
                st.session_state.pending_question = example
                st.rerun()
else:
    n_questions = sum(1 for m in messages if m["role"] == "user")
    st.markdown(
        f'<div class="lx-convtitle"><h2 dir="auto">{esc(st.session_state.conv["title"])}</h2>'
        f"<span>{n_questions} question(s)</span></div>",
        unsafe_allow_html=True,
    )
    for i, msg in enumerate(messages):
        with st.chat_message(msg["role"], avatar=USER_AVATAR if msg["role"] == "user" else ASSISTANT_AVATAR):
            render_text(msg["content"], message_language(msg), f"msg_{i}")
            if msg.get("result"):
                render_result(msg["result"])
    if messages[-1]["role"] == "assistant" and messages[-1].get("result"):
        render_suggestions(messages[-1]["result"])

question = st.chat_input("Posez votre question juridique…") or st.session_state.pop("pending_question", None)
if question:
    answer(question)
