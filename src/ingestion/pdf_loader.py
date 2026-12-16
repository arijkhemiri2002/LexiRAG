"""PDF loading and text cleaning.

The official edition of the Code des Obligations et des Contrats is a text-based
PDF (no OCR needed). Each page is extracted with PyMuPDF, footnotes are separated
from the body text and typographic noise is normalised.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

# A footnote block starts after a line made only of (many) spaces – the Word
# footnote separator rendered as text by the PDF converter.
_FOOTNOTE_SEPARATOR = re.compile(r"^[ \t ]{30,}$")

_CHAR_MAP = {
    "’": "'",  # right single quote
    "‘": "'",
    " ": " ",  # non-breaking space
    " ": " ",
    " ": " ",
    "­": "",  # soft hyphen
    "ﬁ": "fi",
    "ﬂ": "fl",
}


class PDFLoadError(RuntimeError):
    """Raised when the source PDF cannot be read."""


@dataclass
class PageText:
    """Cleaned text of one PDF page."""

    page_number: int  # 1-based, as displayed by PDF viewers
    lines: list[str]
    footnotes: list[str] = field(default_factory=list)


def normalize_text(text: str) -> str:
    """Unicode-normalise a string and replace typographic characters."""
    text = unicodedata.normalize("NFC", text)
    for src, dst in _CHAR_MAP.items():
        text = text.replace(src, dst)
    return text


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def split_footnotes(raw_lines: list[str]) -> tuple[list[str], list[str]]:
    """Separate body lines from the footnote block at the bottom of a page."""
    for i, line in enumerate(raw_lines):
        if _FOOTNOTE_SEPARATOR.match(line):
            body = raw_lines[:i]
            notes = [n.strip() for n in raw_lines[i + 1 :] if n.strip() and n.strip() != "."]
            return body, notes
    return raw_lines, []


def clean_lines(lines: list[str]) -> list[str]:
    """Normalise each line and collapse internal whitespace (keeps blank lines)."""
    cleaned = []
    for line in lines:
        line = normalize_text(line)
        line = re.sub(r"[ \t]+", " ", line).strip()
        cleaned.append(line)
    return cleaned


def load_pdf_pages(pdf_path: Path) -> list[PageText]:
    """Load a PDF and return cleaned per-page text."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise PDFLoadError(
            f"PDF introuvable : {pdf_path}. Lancez d'abord `python scripts/download_sources.py`."
        )
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:  # pymupdf raises several error types
        raise PDFLoadError(f"Impossible d'ouvrir le PDF {pdf_path}: {exc}") from exc

    pages: list[PageText] = []
    with doc:
        if doc.page_count == 0:
            raise PDFLoadError(f"Le PDF {pdf_path} ne contient aucune page.")
        for index, page in enumerate(doc):
            raw = page.get_text("text").split("\n")
            body, notes = split_footnotes(raw)
            pages.append(
                PageText(
                    page_number=index + 1,
                    lines=clean_lines(body),
                    footnotes=[normalize_text(n) for n in notes],
                )
            )
    total_chars = sum(len(" ".join(p.lines)) for p in pages)
    if total_chars < 1000:
        raise PDFLoadError(
            "Le PDF ne contient presque pas de texte extractible (PDF scanné ?). "
            "Un OCR serait nécessaire."
        )
    return pages


def join_wrapped_lines(lines: list[str]) -> str:
    """Re-flow hard-wrapped lines into paragraphs.

    Blank lines and enumerations ("1) ...") start new paragraphs. A line that
    ends with a hyphen is joined without a space (compound words such as
    "dommages-intérêts" are split across lines in the source).
    """
    paragraphs: list[str] = []
    current = ""
    for line in lines:
        if not line:
            if current:
                paragraphs.append(current)
                current = ""
            continue
        starts_item = bool(re.match(r"^(\d+\)|[a-z]\)|-\s|•)", line))
        if current and starts_item:
            paragraphs.append(current)
            current = line
        elif not current:
            current = line
        elif current.endswith("-") and not current.endswith(" -"):
            current += line
        else:
            current += " " + line
    if current:
        paragraphs.append(current)
    return "\n".join(paragraphs)
