from src.ingestion.chunking import build_documents
from src.ingestion.parser import parse_articles
from src.ingestion.pdf_loader import PageText, join_wrapped_lines, normalize_text, split_footnotes


def test_normalize_text_replaces_typography():
    assert normalize_text("l’acte nul") == "l'acte nul"


def test_split_footnotes():
    body, notes = split_footnotes(["Article 1", "texte", " " * 50, "(1) Note de bas de page", "."])
    assert body == ["Article 1", "texte"]
    assert notes == ["(1) Note de bas de page"]


def test_join_wrapped_lines_keeps_compound_hyphen_and_enumerations():
    text = join_wrapped_lines(["recours en dommages-", "intérêts ; sont :", "1) la capacité ;", "2) l'objet."])
    assert text == "recours en dommages-intérêts ; sont :\n1) la capacité ;\n2) l'objet."


PAGES = [
    PageText(1, ["PREFACE", "Article premier", "Texte de la loi de promulgation (ne pas indexer)."]),
    PageText(2, [
        "LIVRE PREMIER", "DES OBLIGATIONS EN GENERAL", "",
        "TITRE PREMIER", "DES CAUSES DES OBLIGATIONS", "",
        "Article Premier",
        "Les obligations dérivent des conventions.",
        "Chapitre Premier", "Des conventions",
        "Section Première", "De la capacité",
        "Article 2 (modifié par la loi n° 1 du",
        "2 janvier 2000).",
        "Premier alinéa de l'article 2 qui cite l'article 1 ci-dessus",
        "Article 1 ne doit pas être un en-tête car hors séquence",
    ]),
    PageText(3, [
        "Article 2 bis (ajouté par la loi n° 3).",
        "Texte bis.",
        "A. De l'administration",
        "Article3",
        "Texte trois.",
        "Article 4 (abrogé par la loi n° 65-5).",
        "(les articles 5 à 9 inclus ont été abrogés par la loi n° 58-1 du",
        "28 janvier 1958).",
        "Article 10",
        "Dernier article.",
    ]),
]


def test_parse_articles_structure_and_metadata():
    result = parse_articles(PAGES)
    ids = [a.article_id for a in result.articles]
    assert ids == ["1", "2", "2 bis", "3", "4", "10"]

    a1, a2 = result.articles[0], result.articles[1]
    assert a1.text == "Les obligations dérivent des conventions."
    assert a1.livre.startswith("LIVRE PREMIER") and a1.titre.startswith("TITRE PREMIER")
    assert a1.chapitre is None
    assert a2.note == "modifié par la loi n° 1 du 2 janvier 2000"
    assert a2.section == "Section Première – De la capacité"
    # an out-of-sequence "Article 1" line stays in the body text
    assert "hors séquence" in a2.text
    assert a2.page_start == 2

    art3 = result.articles[3]
    assert art3.text == "Texte trois."  # "Article3" without space is recognised
    assert art3.section.endswith("A. De l'administration")
    assert result.articles[4].status == "abrogé"

    assert len(result.abrogated_ranges) == 1
    rng = result.abrogated_ranges[0]
    assert (rng.start, rng.end) == (5, 9)
    assert "58-1" in rng.text and "1958" in rng.text

    report = result.coverage_report(last_article=10)
    assert report["missing_numbers"] == []


def test_build_documents_chunks_long_articles_and_keeps_metadata():
    result = parse_articles(PAGES)
    result.articles[0].text = " ".join(["phrase longue."] * 300)  # ~4500 chars
    docs = build_documents(result.articles, result.abrogated_ranges, "src", "http://x", chunk_size=1000,
                           chunk_overlap=100)
    first = [d for d in docs if d.metadata["article_id"] == "1"]
    assert len(first) > 1
    assert all(d.page_content.startswith("Article 1 du Code des obligations") for d in first)
    assert {d.metadata["n_chunks"] for d in first} == {len(first)}
    assert len({d.metadata["chunk_id"] for d in docs}) == len(docs)
    abrog = [d for d in docs if d.metadata["doc_type"] == "abrogation"]
    assert abrog[0].metadata["article_range"] == [5, 9]
