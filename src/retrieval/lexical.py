"""BM25 lexical retrieval over the same chunks (baseline and hybrid component)."""
from __future__ import annotations

import re
import unicodedata

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.retrieval.retriever import RetrievedArticle, _to_result

# Small French stop-word list (articles, prepositions, pronouns, auxiliaries).
FRENCH_STOPWORDS = set(
    """a au aux avec ce ces cet cette d dans de des du elle elles en est et etre eux il ils
    j je l la le les leur leurs lui m ma mais me meme mes moi mon n ne nos notre nous on ou
    par pas pour qu que qui s sa se ses si son sont sur t ta te tes toi ton tu un une vos
    votre vous y ont a ete peut peuvent fait faire quel quelle quels quelles comment quand
    est-ce cela ceci ainsi lorsque article code""".split()
)


def _strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def tokenize(text: str) -> list[str]:
    text = _strip_accents(text.lower())
    tokens = re.findall(r"[a-z0-9]+", text)
    # crude French stemming: drop plural "s"/"x" on longer words
    out = []
    for t in tokens:
        if t in FRENCH_STOPWORDS or len(t) < 2:
            continue
        if len(t) > 4 and t[-1] in "sx":
            t = t[:-1]
        out.append(t)
    return out


class BM25Retriever:
    def __init__(self, docs: list[Document]):
        self.docs = docs
        self.bm25 = BM25Okapi([tokenize(d.page_content) for d in docs])

    def search(self, query: str, k: int = 5) -> list[RetrievedArticle]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: list[RetrievedArticle] = []
        seen: set[str] = set()
        for i in order:
            aid = str(self.docs[i].metadata["article_id"])
            if aid in seen:
                continue
            seen.add(aid)
            results.append(_to_result(self.docs[i], float(scores[i]), "bm25"))
            if len(results) == k:
                break
        return results


def reciprocal_rank_fusion(rankings: list[list[RetrievedArticle]], k: int, rrf_k: int = 60
                           ) -> list[RetrievedArticle]:
    """Fuse several ranked lists (Cormack et al., 2009). The dense hit is kept as
    representative so that its cosine score remains available for thresholding."""
    fused: dict[str, float] = {}
    best: dict[str, RetrievedArticle] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            fused[hit.article_id] = fused.get(hit.article_id, 0.0) + 1.0 / (rrf_k + rank)
            best.setdefault(hit.article_id, hit)
    order = sorted(fused, key=fused.get, reverse=True)[:k]
    return [best[a] for a in order]
