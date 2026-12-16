"""Split the cleaned COC text into legal articles with hierarchical metadata.

Structure of the official edition::

    LIVRE PREMIER / DES OBLIGATIONS EN GENERAL
      TITRE II
        Chapitre Premier / Des obligations qui dérivent des conventions ...
          Section Première / De la capacité
            Article 3
            Toute personne est capable ...

Article headers may carry an amendment note, e.g.
``Article 5 (modifié par le décret du 3 août 1956).``. Whole ranges of repealed
articles are announced by notes such as
``(les articles 684 à 699 inclus ont été abrogés par la loi n° 58-1 ...)``.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field

from src.ingestion.pdf_loader import PageText, join_wrapped_lines

logger = logging.getLogger(__name__)

_ROMAN = r"[IVXL]+"
# Headings stand alone on their line; matching the whole line avoids confusing
# them with in-text references such as "chapitre II du présent titre".
HEADING_PATTERNS: dict[str, re.Pattern[str]] = {
    "livre": re.compile(rf"^LIVRE\s+(PREMIER|{_ROMAN})\s*\.?$"),
    "titre": re.compile(rf"^TITRE\s+(PREMIER|{_ROMAN})\s*\.?$"),
    "chapitre": re.compile(rf"^(?:Chapitre|CHAPITRE)\s+(Premier|PREMIER|{_ROMAN})\s*\.?$"),
    "section": re.compile(rf"^(?:Section|SECTION)\s+(Premi[eè]re|PREMIERE|{_ROMAN})\s*\.?$"),
}
_LEVELS = ["livre", "titre", "chapitre", "section"]

ARTICLE_HEADER = re.compile(
    r"^Article\s*(?P<num>[Pp]remier|\d{1,4})"  # "Article1446" occurs in the source
    r"(?:\s+(?P<suffix>bis|ter|quater|quinquies))?"
    r"\s*(?P<rest>\(.*)?\s*\.?\s*$"
)
ABROGATION_RANGE = re.compile(
    r"^\(\s*les articles\s+(?P<start>\d+)\s+(?:à|a)\s+(?P<end>\d+)", re.IGNORECASE
)
_SUFFIX_ORDER = {None: 0, "bis": 1, "ter": 2, "quater": 3, "quinquies": 4}
# Lettered sub-headings inside a section, e.g. "A. De l'administration de la société".
SUBHEADING = re.compile(r"^[A-H]\.\s+(De|Des|Du)\b")


@dataclass
class Article:
    article_id: str  # "1", "93 bis"
    number: int
    suffix: str | None
    text: str
    note: str | None = None  # amendment / repeal note from the header
    status: str = "en vigueur"  # or "abrogé"
    livre: str | None = None
    titre: str | None = None
    chapitre: str | None = None
    section: str | None = None
    page_start: int = 0
    page_end: int = 0

    @property
    def hierarchy(self) -> str:
        return " > ".join(p for p in (self.livre, self.titre, self.chapitre, self.section) if p)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["hierarchy"] = self.hierarchy
        return d


@dataclass
class AbrogatedRange:
    start: int
    end: int
    text: str
    page: int
    hierarchy: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ParseResult:
    articles: list[Article]
    abrogated_ranges: list[AbrogatedRange]
    footnotes: list[dict] = field(default_factory=list)

    def coverage_report(self, last_article: int = 1632) -> dict:
        """Which article numbers are neither parsed nor declared repealed."""
        found = {a.number for a in self.articles}
        repealed = set()
        for r in self.abrogated_ranges:
            repealed.update(range(r.start, r.end + 1))
        missing = sorted(set(range(1, last_article + 1)) - found - repealed)
        return {
            "articles_parsed": len(self.articles),
            "articles_in_force": sum(a.status == "en vigueur" for a in self.articles),
            "articles_repealed_individually": sum(a.status == "abrogé" for a in self.articles),
            "repealed_ranges": len(self.abrogated_ranges),
            "numbers_in_repealed_ranges": len(repealed),
            "missing_numbers": missing,
        }


def _article_number(raw: str) -> int:
    return 1 if raw.lower() == "premier" else int(raw)


def _find_code_start(pages: list[PageText]) -> tuple[int, int]:
    """Locate the first line of the code itself (after preface and promulgation law)."""
    for pi, page in enumerate(pages):
        for li, line in enumerate(page.lines):
            if HEADING_PATTERNS["livre"].match(line):
                return pi, li
    raise ValueError("Début du code introuvable (aucune ligne 'LIVRE PREMIER').")


def _is_structural(line: str) -> bool:
    return bool(
        ARTICLE_HEADER.match(line)
        or ABROGATION_RANGE.match(line)
        or any(p.match(line) for p in HEADING_PATTERNS.values())
    )


def parse_articles(pages: list[PageText]) -> ParseResult:
    """Parse pages into articles, repealed ranges and footnotes."""
    start_page, start_line = _find_code_start(pages)
    stream: list[tuple[int, str]] = []
    footnotes: list[dict] = []
    for pi in range(start_page, len(pages)):
        page = pages[pi]
        lines = page.lines[start_line:] if pi == start_page else page.lines
        stream.extend((page.page_number, line) for line in lines)
        footnotes.extend({"page": page.page_number, "text": n} for n in page.footnotes)

    hierarchy: dict[str, str | None] = {lvl: None for lvl in _LEVELS}
    articles: list[Article] = []
    ranges: list[AbrogatedRange] = []
    current: Article | None = None
    body: list[str] = []
    last_key = (0, 0)

    def flush() -> None:
        nonlocal current, body
        if current is not None:
            current.text = join_wrapped_lines(body).strip()
            if not current.text and current.note and "abrog" in current.note.lower():
                current.status = "abrogé"
            articles.append(current)
        current, body = None, []

    def read_parenthetical(i: int, first: str) -> tuple[str, int]:
        """Read a '(...)' note that may span several lines; return (text, next index)."""
        parts = [first]
        depth = first.count("(") - first.count(")")
        while depth > 0 and i < len(stream):
            nxt = stream[i][1]
            if _is_structural(nxt):
                break
            parts.append(nxt)
            depth += nxt.count("(") - nxt.count(")")
            i += 1
        return join_wrapped_lines(parts), i

    i = 0
    while i < len(stream):
        page_no, line = stream[i]
        i += 1

        # 1) Headings (Livre / Titre / Chapitre / Section)
        level = next((lvl for lvl, p in HEADING_PATTERNS.items() if p.match(line)), None)
        if level is not None:
            flush()
            title_lines = [line]
            while i < len(stream) and len(title_lines) < 4:
                nxt = stream[i][1]
                if not nxt or _is_structural(nxt) or nxt.startswith("("):
                    break
                title_lines.append(nxt)
                i += 1
            heading = title_lines[0]
            if len(title_lines) > 1:
                heading += " – " + " ".join(title_lines[1:])
            hierarchy[level] = heading
            for lower in _LEVELS[_LEVELS.index(level) + 1 :]:
                hierarchy[lower] = None
            continue

        # 2) Repealed range note
        m_range = ABROGATION_RANGE.match(line)
        if m_range:
            flush()
            text, i = read_parenthetical(i, line)
            ranges.append(
                AbrogatedRange(
                    start=int(m_range["start"]),
                    end=int(m_range["end"]),
                    text=text.strip("() "),
                    page=page_no,
                    hierarchy=" > ".join(h for h in hierarchy.values() if h),
                )
            )
            continue

        # 3) Article header
        m_art = ARTICLE_HEADER.match(line)
        if m_art:
            number = _article_number(m_art["num"])
            suffix = m_art["suffix"]
            key = (number, _SUFFIX_ORDER[suffix])
            if key > last_key:
                flush()
                note = None
                if m_art["rest"]:
                    note, i = read_parenthetical(i, m_art["rest"])
                    note = note.strip().rstrip(".").strip()
                    if note.startswith("(") and note.endswith(")"):
                        note = note[1:-1].strip()
                current = Article(
                    article_id=f"{number} {suffix}" if suffix else str(number),
                    number=number,
                    suffix=suffix,
                    text="",
                    note=note,
                    page_start=page_no,
                    page_end=page_no,
                    **hierarchy,
                )
                last_key = key
                continue
            logger.warning("En-tête d'article hors séquence ignoré p.%s: %r", page_no, line)

        # 4) Lettered sub-heading: refines the current section title
        if SUBHEADING.match(line):
            flush()
            base = (hierarchy["section"] or "").split(" / ")[0]
            hierarchy["section"] = f"{base} / {line}" if base else line
            continue

        # 5) Body text
        if current is not None:
            body.append(line)
            if line:
                current.page_end = page_no

    flush()
    return ParseResult(articles=articles, abrogated_ranges=ranges, footnotes=footnotes)
