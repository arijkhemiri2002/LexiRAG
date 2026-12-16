"""End-to-end ingestion: PDF -> cleaned text -> articles -> chunks (JSONL)."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document

from src.config import PROJECT_ROOT, Settings, get_settings
from src.ingestion.chunking import build_documents
from src.ingestion.parser import parse_articles
from src.ingestion.pdf_loader import file_sha256, load_pdf_pages

logger = logging.getLogger(__name__)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Document]:
    """Read chunks written by :func:`run_ingestion`."""
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Lancez `python scripts/build_index.py` pour générer le corpus."
        )
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(Document(page_content=row["page_content"], metadata=row["metadata"]))
    return docs


def load_articles(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_ingestion(settings: Settings | None = None) -> dict:
    """Parse the PDF and write ``articles.jsonl``, ``chunks.jsonl`` and a report."""
    settings = settings or get_settings()
    pdf = settings.raw_pdf_path
    logger.info("Lecture du PDF %s", pdf)
    pages = load_pdf_pages(pdf)
    result = parse_articles(pages)
    if not result.articles:
        raise RuntimeError("Aucun article extrait du PDF : format inattendu.")

    docs = build_documents(
        result.articles,
        result.abrogated_ranges,
        source=settings.source_name,
        source_url=settings.source_url,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    out = settings.processed_dir
    _write_jsonl(settings.articles_path, [a.to_dict() for a in result.articles])
    _write_jsonl(out / "abrogated_ranges.jsonl", [r.to_dict() for r in result.abrogated_ranges])
    _write_jsonl(out / "footnotes.jsonl", result.footnotes)
    _write_jsonl(
        settings.chunks_path,
        [{"page_content": d.page_content, "metadata": d.metadata} for d in docs],
    )

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pdf_path": pdf.relative_to(PROJECT_ROOT).as_posix()
        if pdf.is_relative_to(PROJECT_ROOT)
        else str(pdf),
        "source_url": settings.source_url,
        "pdf_sha256": file_sha256(pdf),
        "pdf_pages": len(pages),
        "chunks": len(docs),
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        **result.coverage_report(),
    }
    with open(out / "ingestion_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info(
        "%d articles, %d chunks, numéros manquants : %s",
        report["articles_parsed"],
        report["chunks"],
        report["missing_numbers"],
    )
    return report
