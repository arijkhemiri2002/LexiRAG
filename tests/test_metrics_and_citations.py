import math

import pytest

from src.evaluation.metrics import (
    evaluate_ranking,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.generation.citations import extract_citations, verify_citations
from src.retrieval.retriever import _merge_chunks, extract_article_refs

RANKED = ["10", "7", "3", "5"]


def test_recall_precision_hit():
    rel = {"7", "5"}
    assert recall_at_k(RANKED, rel, 1) == 0.0
    assert recall_at_k(RANKED, rel, 2) == 0.5
    assert recall_at_k(RANKED, rel, 4) == 1.0
    assert precision_at_k(RANKED, rel, 2) == 0.5
    assert precision_at_k(["7"], rel, 5) == pytest.approx(0.2)  # denominator is k
    assert hit_rate_at_k(RANKED, rel, 1) == 0.0 and hit_rate_at_k(RANKED, rel, 2) == 1.0


def test_mrr_and_ndcg():
    assert reciprocal_rank(RANKED, {"3"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"99"}) == 0.0
    # single relevant doc at rank 2: DCG = 1/log2(3), IDCG = 1
    assert ndcg_at_k(RANKED, {"7"}, 5) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k(["7", "5"], {"7", "5"}, 2) == pytest.approx(1.0)
    m = evaluate_ranking(RANKED, {"10"}, (1, 3))
    assert m["mrr"] == 1.0 and m["ndcg@1"] == 1.0 and m["precision@3"] == pytest.approx(1 / 3)


def test_extract_article_refs():
    assert extract_article_refs("Selon l'article 242 et l'art. 93 bis, puis Article 7") == ["242", "93 bis", "7"]
    assert extract_article_refs("aucune référence ici, partie 3") == []


def test_extract_citations_handles_enumerations():
    assert extract_citations("les articles 5, 6 et 7 du COC") == ["5", "6", "7"]


def test_verify_citations():
    check = verify_citations("Voir l'article 242 et l'article 999 du COC.", {"242", "243"})
    assert check.verified == ["242"]
    assert check.unverified == ["999"]
    assert not check.all_verified
    # an article inside a retrieved repealed range is considered verified
    check = verify_citations("Les articles 684 à 699 ont été abrogés ; l'article 690 aussi.", {"684-699"})
    assert check.unverified == []


def test_merge_chunks_removes_overlap():
    a = "Le vendeur garantit les vices de la chose vendue au moment"
    b = "de la chose vendue au moment de la délivrance."
    assert _merge_chunks([a, b]) == "Le vendeur garantit les vices de la chose vendue au moment de la délivrance."


def test_cross_reference_inside_retrieved_article_is_not_a_hallucination():
    art_672 = "Les règles des articles 384 à 390 s'appliquent à la déchéance en matière d'action rédhibitoire."
    check = verify_citations("Délai de 30 jours (article 672) ; voir aussi l'article 384.", {"672"}, [art_672])
    assert check.verified == ["672"]
    assert check.referenced == ["384"]
    assert check.unverified == []
