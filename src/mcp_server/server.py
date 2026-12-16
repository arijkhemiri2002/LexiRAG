"""MCP server exposing the COC legal corpus as tools.

Tools
-----
* ``search_legal_articles(query, top_k)`` – semantic (+ exact reference) search
  over the Code des obligations et des contrats; returns articles with their
  citation, excerpt, score and position in the code.
* ``get_article(article_id)`` – full text of one article by number.

Run (stdio transport, used by the LexiRAG agent)::

    python -m src.mcp_server.server

or over HTTP (for MCP Inspector / other clients)::

    python -m src.mcp_server.server --transport streamable-http --port 8765

All logs go to stderr: with the stdio transport, stdout carries the protocol.
"""
from __future__ import annotations

import argparse
import logging
import sys
import threading

from mcp.server.fastmcp import FastMCP

from src.config import get_settings

logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpcore", "huggingface_hub", "sentence_transformers"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
logger = logging.getLogger("lexirag.mcp")

mcp = FastMCP(
    "lexirag-coc",
    instructions=(
        "Outils de recherche dans le Code des obligations et des contrats tunisien (COC, "
        "édition officielle 2005, en français). Utilisez search_legal_articles pour trouver "
        "les articles pertinents et get_article pour lire un article précis."
    ),
)

_retriever = None
_lock = threading.Lock()
MAX_TOP_K = 10


def get_retriever():
    """Load the retriever (embedding model + Qdrant) once, on first use."""
    global _retriever
    with _lock:
        if _retriever is None:
            from src.retrieval.retriever import LegalRetriever

            _retriever = LegalRetriever(get_settings())
            logger.info("Retriever prêt (collection %s)", _retriever.settings.collection_name)
    return _retriever


@mcp.tool()
def search_legal_articles(query: str, top_k: int = 5) -> dict:
    """Recherche les articles du Code des obligations et des contrats tunisien (COC)
    pertinents pour une question juridique en français.

    Args:
        query: question ou mots-clés juridiques en français (ex. "délai de prescription
            de l'action en garantie des vices cachés"). Une référence explicite
            ("article 242") déclenche aussi une recherche exacte.
        top_k: nombre d'articles à renvoyer (1 à 10, défaut 5).

    Returns:
        Un objet avec la liste ``articles`` (numéro, citation, extrait, score, position
        dans le code, statut en vigueur/abrogé) et ``evidence_is_weak`` qui vaut true
        lorsque aucun article ne semble réellement pertinent.
    """
    try:
        top_k = max(1, min(int(top_k), MAX_TOP_K))
        retriever = get_retriever()
        results = retriever.search(query, k=top_k)
        return {
            "query": query,
            "evidence_is_weak": retriever.evidence_is_weak(results),
            "articles": [r.to_dict() for r in results],
        }
    except Exception as exc:  # report errors to the model instead of crashing the server
        logger.exception("search_legal_articles a échoué")
        return {"query": query, "error": str(exc), "articles": [], "evidence_is_weak": True}


@mcp.tool()
def get_article(article_id: str) -> dict:
    """Renvoie le texte intégral d'un article du COC à partir de son numéro.

    Args:
        article_id: numéro de l'article, ex. "242", "93 bis" ou "premier".

    Returns:
        L'article (texte, citation, pages, statut) ou ``found: false`` s'il n'existe pas.
    """
    try:
        hit = get_retriever().get_article(article_id)
        if hit is None:
            return {"found": False, "article_id": article_id,
                    "message": f"Aucun article '{article_id}' dans le COC indexé."}
        return {"found": True, "article": hit.to_dict()}
    except Exception as exc:
        logger.exception("get_article a échoué")
        return {"found": False, "article_id": article_id, "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Serveur MCP LexiRAG")
    parser.add_argument("--transport", choices=["stdio", "streamable-http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--lazy", action="store_true",
        help="charger le modèle au premier appel plutôt qu'au démarrage",
    )
    args = parser.parse_args()
    if not args.lazy:
        # Loading torch + the embedding model takes 15-60 s on CPU: do it before
        # serving so that the first tool call does not hit the client's timeout.
        get_retriever()
    if args.transport != "stdio":
        mcp.settings.host = args.host
        mcp.settings.port = args.port
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
