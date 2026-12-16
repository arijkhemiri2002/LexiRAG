"""Turn parsed articles into LangChain ``Document`` chunks with citation metadata.

Chunking strategy: the article is the natural legal unit, so each article is a
chunk. The few long articles (> ``chunk_size`` characters) are split with a
recursive splitter; every sub-chunk keeps the article metadata so that any hit
can still be cited as "Article N du COC".

The indexed text is prefixed with the article number and its position in the
code (livre / titre / chapitre / section): headings such as "De la vente" carry
meaning that helps semantic retrieval.
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.parser import AbrogatedRange, Article

CODE_NAME = "Code des obligations et des contrats"


def article_label(article_id: str) -> str:
    return f"Article {article_id} du {CODE_NAME}"


def _base_metadata(source: str, source_url: str) -> dict:
    return {"source": source, "source_url": source_url, "code": "COC"}


def article_to_documents(
    article: Article,
    source: str,
    source_url: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> list[Document]:
    meta = {
        **_base_metadata(source, source_url),
        "doc_type": "article",
        "article_id": article.article_id,
        "article_number": article.number,
        "article_suffix": article.suffix,
        "status": article.status,
        "note": article.note,
        "livre": article.livre,
        "titre": article.titre,
        "chapitre": article.chapitre,
        "section": article.section,
        "hierarchy": article.hierarchy,
        "page_start": article.page_start,
        "page_end": article.page_end,
    }

    if article.status == "abrogé":
        body = f"Article abrogé ({article.note})." if article.note else "Article abrogé."
    else:
        body = article.text
        if article.note:
            body = f"({article.note})\n{body}"

    if len(body) <= chunk_size:
        pieces = [body]
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n", "; ", ". ", ", ", " "],
        )
        pieces = splitter.split_text(body)

    header = article_label(article.article_id)
    if article.hierarchy:
        header += f"\n[{article.hierarchy}]"

    docs = []
    for idx, piece in enumerate(pieces):
        docs.append(
            Document(
                page_content=f"{header}\n{piece}",
                metadata={
                    **meta,
                    "chunk_id": f"coc-art-{article.article_id.replace(' ', '-')}-{idx}",
                    "chunk_index": idx,
                    "n_chunks": len(pieces),
                    "text": piece,
                },
            )
        )
    return docs


def abrogation_to_document(rng: AbrogatedRange, source: str, source_url: str) -> Document:
    text = f"Les articles {rng.start} à {rng.end} du {CODE_NAME} sont abrogés : {rng.text}."
    return Document(
        page_content=f"Articles {rng.start} à {rng.end} du {CODE_NAME} (abrogés)\n"
        f"[{rng.hierarchy}]\n{text}",
        metadata={
            **_base_metadata(source, source_url),
            "doc_type": "abrogation",
            "chunk_id": f"coc-abrog-{rng.start}-{rng.end}",
            "article_id": f"{rng.start}-{rng.end}",
            "article_number": rng.start,
            "article_range": [rng.start, rng.end],
            "status": "abrogé",
            "hierarchy": rng.hierarchy,
            "page_start": rng.page,
            "page_end": rng.page,
            "chunk_index": 0,
            "n_chunks": 1,
            "text": text,
        },
    )


def build_documents(
    articles: list[Article],
    ranges: list[AbrogatedRange],
    source: str,
    source_url: str,
    chunk_size: int = 1200,
    chunk_overlap: int = 150,
) -> list[Document]:
    docs: list[Document] = []
    for art in articles:
        docs.extend(article_to_documents(art, source, source_url, chunk_size, chunk_overlap))
    for rng in ranges:
        docs.append(abrogation_to_document(rng, source, source_url))
    ids = [d.metadata["chunk_id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("Identifiants de chunks dupliqués : vérifier le parsing.")
    return docs
