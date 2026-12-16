"""Article-level semantic retrieval over the COC corpus.

Results are de-duplicated at the *article* level (an article split into several
chunks is returned once, with its best-scoring excerpt), since articles are the
unit that is cited and evaluated.

When the question explicitly names an article ("article 242", "art. 93 bis"),
an exact metadata lookup is added in front of the semantic hits: embeddings are
poor at matching numbers.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass
from functools import lru_cache

from langchain_core.documents import Document
from qdrant_client.http import models as qm

from src.config import Settings, get_settings
from src.ingestion.chunking import CODE_NAME
from src.retrieval.embeddings import get_embeddings
from src.retrieval.vector_store import create_client, open_store

logger = logging.getLogger(__name__)

ARTICLE_REF = re.compile(
    r"\bart(?:icle|\.)?s?\s*(\d{1,4})(?:\s+(bis|ter|quater))?\b", re.IGNORECASE
)


@dataclass
class RetrievedArticle:
    article_id: str
    score: float
    text: str
    hierarchy: str
    page_start: int
    page_end: int
    status: str
    note: str | None
    source: str
    source_url: str
    match_type: str = "semantic"  # "semantic" | "exact"
    doc_type: str = "article"
    rerank_score: float | None = None  # cross-encoder logit, when reranking is enabled

    @property
    def citation(self) -> str:
        if self.doc_type == "abrogation":
            label = f"Articles {self.article_id.replace('-', ' à ')} du {CODE_NAME}"
        else:
            label = f"Article {self.article_id} du {CODE_NAME}"
        pages = (
            f"p. {self.page_start}"
            if self.page_start == self.page_end
            else f"p. {self.page_start}-{self.page_end}"
        )
        return f"{label} ({pages}, {self.source})"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["citation"] = self.citation
        d["score"] = round(float(self.score), 4)
        if self.rerank_score is not None:
            d["rerank_score"] = round(float(self.rerank_score), 4)
        return d


# Arabic: "الفصل 242" (the COC numbers its articles as fusul), "بالفصل 93 مكرر", "المادة 7".
ARABIC_ARTICLE_REF = re.compile(
    r"(?:الفصول|الفصلين|الفصل|فصول|فصل|المواد|المادة)\s*(\d{1,4})(?:\s*(مكرر|bis))?", re.IGNORECASE
)
# Eastern Arabic (٠-٩) and Persian (۰-۹) digits -> 0-9
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def normalize_digits(text: str) -> str:
    return text.translate(_DIGITS)


def extract_article_refs(text: str) -> list[str]:
    """Return article ids mentioned in ``text`` ("242", "93 bis"), in order, unique.

    French/English ("article 242", "art. 93 bis") and Arabic ("الفصل 242") forms.
    """
    text = normalize_digits(text)
    found: list[tuple[int, str]] = []
    for m in ARTICLE_REF.finditer(text):
        aid = f"{int(m.group(1))} {m.group(2).lower()}" if m.group(2) else str(int(m.group(1)))
        found.append((m.start(), aid))
    for m in ARABIC_ARTICLE_REF.finditer(text):
        aid = f"{int(m.group(1))} bis" if m.group(2) else str(int(m.group(1)))
        found.append((m.start(), aid))
    seen: list[str] = []
    for _, aid in sorted(found):
        if aid not in seen:
            seen.append(aid)
    return seen


def _to_result(doc: Document, score: float, match_type: str) -> RetrievedArticle:
    m = doc.metadata
    return RetrievedArticle(
        article_id=str(m["article_id"]),
        score=float(score),
        text=m.get("text", doc.page_content),
        hierarchy=m.get("hierarchy") or "",
        page_start=int(m.get("page_start") or 0),
        page_end=int(m.get("page_end") or 0),
        status=m.get("status", "en vigueur"),
        note=m.get("note"),
        source=m.get("source", ""),
        source_url=m.get("source_url", ""),
        match_type=match_type,
        doc_type=m.get("doc_type", "article"),
    )


class LegalRetriever:
    """Semantic + exact-reference retrieval of COC articles stored in Qdrant."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.embeddings = get_embeddings(self.settings.embedding_model, self.settings.embedding_device)
        self.client = create_client(self.settings)
        self.store = open_store(self.embeddings, self.settings, client=self.client)
        self._abrogations: list[Document] | None = None
        self.reranker = (
            get_reranker(self.settings.reranker_model, self.settings.embedding_device)
            if self.settings.reranker_model
            else None
        )

    # -- exact lookup ------------------------------------------------------
    def _scroll(self, flt: qm.Filter, limit: int = 50) -> list[Document]:
        points, _ = self.client.scroll(
            collection_name=self.settings.collection_name,
            scroll_filter=flt,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        return [
            Document(page_content=p.payload.get("page_content", ""), metadata=p.payload.get("metadata", {}))
            for p in points
        ]

    def get_article(self, article_id: str) -> RetrievedArticle | None:
        """Return the full text of one article (or the repeal note covering it)."""
        article_id = re.sub(r"\s+", " ", article_id.strip().lower())
        article_id = "1" if article_id in {"premier", "1er"} else article_id
        docs = self._scroll(
            qm.Filter(must=[qm.FieldCondition(key="metadata.article_id", match=qm.MatchValue(value=article_id))])
        )
        docs = [d for d in docs if d.metadata.get("doc_type") == "article"]
        if docs:
            docs.sort(key=lambda d: d.metadata.get("chunk_index", 0))
            result = _to_result(docs[0], 1.0, "exact")
            if len(docs) > 1:
                result.text = _merge_chunks([d.metadata.get("text", "") for d in docs])
                result.page_end = max(int(d.metadata.get("page_end") or 0) for d in docs)
            return result

        num = re.match(r"\d+", article_id)
        if num:  # maybe inside a repealed range
            n = int(num.group())
            for d in self._abrogation_docs():
                lo, hi = d.metadata["article_range"]
                if lo <= n <= hi:
                    return _to_result(d, 1.0, "exact")
        return None

    def _abrogation_docs(self) -> list[Document]:
        if self._abrogations is None:
            self._abrogations = self._scroll(
                qm.Filter(must=[qm.FieldCondition(key="metadata.doc_type", match=qm.MatchValue(value="abrogation"))]),
                limit=100,
            )
        return self._abrogations

    # -- semantic search ---------------------------------------------------
    def dense_search(self, query: str, k: int) -> list[RetrievedArticle]:
        """Dense retrieval only (Qdrant cosine similarity), one hit per article."""
        hits = self.store.similarity_search_with_score(query, k=k * 3)
        results: list[RetrievedArticle] = []
        seen: set[str] = set()
        for doc, score in hits:  # hits are sorted by decreasing score
            aid = str(doc.metadata.get("article_id"))
            if aid in seen:
                continue
            seen.add(aid)
            results.append(_to_result(doc, score, "semantic"))
            if len(results) == k:
                break
        return results

    def semantic_search(self, query: str, k: int | None = None, rerank: bool = True) -> list[RetrievedArticle]:
        """Dense retrieval of candidates, then cross-encoder reranking (if enabled)."""
        k = k or self.settings.top_k
        if not (rerank and self.reranker):
            return self.dense_search(query, k)
        candidates = self.dense_search(query, max(k, self.settings.rerank_candidates))
        if not candidates:
            return []
        scores = self.reranker.predict([(query, c.text) for c in candidates], show_progress_bar=False)
        for cand, s in zip(candidates, scores):
            cand.rerank_score = float(s)
        candidates.sort(key=lambda c: c.rerank_score, reverse=True)
        return candidates[:k]

    def search(self, query: str, k: int | None = None, use_exact_match: bool = True) -> list[RetrievedArticle]:
        """Hybrid search: explicit article references first, then semantic hits."""
        if not query or not query.strip():
            raise ValueError("La requête est vide.")
        k = k or self.settings.top_k
        results: list[RetrievedArticle] = []
        if use_exact_match:
            for aid in extract_article_refs(query)[:k]:
                hit = self.get_article(aid)
                if hit and hit.article_id not in {r.article_id for r in results}:
                    results.append(hit)
        for hit in self.semantic_search(query, k):
            if len(results) >= k:
                break
            if hit.article_id not in {r.article_id for r in results}:
                results.append(hit)
        return results

    def evidence_is_weak(self, results: list[RetrievedArticle]) -> bool:
        """True when nothing relevant was found (no exact hit and low semantic scores)."""
        if not results:
            return True
        if any(r.match_type == "exact" for r in results):
            return False
        reranked = [r.rerank_score for r in results if r.rerank_score is not None]
        if reranked:
            return max(reranked) < self.settings.min_rerank_score
        return max(r.score for r in results) < self.settings.min_relevance_score


@lru_cache(maxsize=1)
def get_reranker(model_name: str, device: str = "cpu"):
    from sentence_transformers import CrossEncoder

    logger.info("Chargement du reranker %s", model_name)
    return CrossEncoder(model_name, device=device)


def _merge_chunks(pieces: list[str]) -> str:
    """Concatenate overlapping chunks, removing the duplicated overlap."""
    merged = pieces[0]
    for piece in pieces[1:]:
        overlap = 0
        for size in range(min(len(merged), len(piece)), 20, -1):
            if merged.endswith(piece[:size]):
                overlap = size
                break
        merged += ("" if overlap else "\n") + piece[overlap:]
    return merged
