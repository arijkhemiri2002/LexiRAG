"""Ingest the COC PDF and (re)build the Qdrant index.

Usage:
    python scripts/build_index.py              # ingestion + indexing
    python scripts/build_index.py --skip-index # ingestion only (JSONL files)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import get_settings  # noqa: E402
from src.ingestion.pipeline import load_chunks, run_ingestion  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-index", action="store_true", help="ne pas indexer dans Qdrant")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_settings()

    report = run_ingestion(settings)
    print(json.dumps({k: v for k, v in report.items()}, ensure_ascii=False, indent=2))
    if args.skip_index:
        return 0

    from src.retrieval.embeddings import get_embeddings
    from src.retrieval.vector_store import build_index

    docs = load_chunks(settings.chunks_path)
    t0 = time.perf_counter()
    embeddings = get_embeddings(settings.embedding_model, settings.embedding_device)
    build_index(docs, embeddings, settings)
    target = settings.qdrant_url or settings.qdrant_path
    print(f"Index Qdrant prêt : {len(docs)} chunks dans '{settings.collection_name}' "
          f"({target}) en {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
