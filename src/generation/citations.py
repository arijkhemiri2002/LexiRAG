"""Check that the articles cited in an answer were actually retrieved.

This is a guard-rail against hallucinated citations: every "article N" in the
generated answer is compared with the set of articles returned by the tools.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.retrieval.retriever import extract_article_refs, normalize_digits

_ENUM = re.compile(r"\barticles\s+((?:\d{1,4}(?:\s+bis)?\s*(?:,|et|and)\s*)+\d{1,4}(?:\s+bis)?)", re.IGNORECASE)
# Arabic: "الفصول 5 و7 و9", "الفصلين 242 و 243", "الفصول 5، 7"
_ENUM_AR = re.compile(r"(?:الفصول|الفصلين|فصول)\s*((?:\d{1,4}(?:\s*مكرر)?\s*(?:،|,|و)\s*)+\d{1,4}(?:\s*مكرر)?)")


@dataclass
class CitationCheck:
    cited: list[str] = field(default_factory=list)
    verified: list[str] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)
    referenced: list[str] = field(default_factory=list)

    @property
    def all_verified(self) -> bool:
        return not self.unverified


def extract_citations(answer: str) -> list[str]:
    """Article ids cited in ``answer``, including enumerations ("articles 5, 7 et 9")."""
    answer = normalize_digits(answer)
    cited = extract_article_refs(answer)
    for m in _ENUM.finditer(answer):
        for num in re.findall(r"\d{1,4}(?:\s+bis)?", m.group(1)):
            aid = re.sub(r"\s+", " ", num.strip())
            if aid not in cited:
                cited.append(aid)
    for m in _ENUM_AR.finditer(answer):
        for num, bis in re.findall(r"(\d{1,4})(\s*مكرر)?", m.group(1)):
            aid = f"{int(num)} bis" if bis else str(int(num))
            if aid not in cited:
                cited.append(aid)
    return cited


def _covered_by_range(article_id: str, retrieved_ids: set[str]) -> bool:
    num = re.match(r"\d+", article_id)
    if not num:
        return False
    n = int(num.group())
    for rid in retrieved_ids:
        m = re.fullmatch(r"(\d+)-(\d+)", rid)
        if m and int(m.group(1)) <= n <= int(m.group(2)):
            return True
    return False


def verify_citations(
    answer: str,
    retrieved_ids: set[str] | list[str],
    retrieved_texts: list[str] | None = None,
) -> CitationCheck:
    """Classify every article cited in ``answer``:

    * verified   – returned by the tools (or inside a retrieved repealed range);
    * referenced – not retrieved, but mentioned in the text of a retrieved article
                   (e.g. art. 672 says "les règles des articles 384 à 390 s'appliquent");
    * unverified – neither: a possible hallucination.
    """
    retrieved = {str(r) for r in retrieved_ids}
    mentioned: set[str] = set()
    for text in retrieved_texts or []:
        mentioned.update(extract_citations(text))
    check = CitationCheck()
    for aid in extract_citations(answer):
        check.cited.append(aid)
        if aid in retrieved or _covered_by_range(aid, retrieved):
            check.verified.append(aid)
        elif aid in mentioned:
            check.referenced.append(aid)
        else:
            check.unverified.append(aid)
    return check
