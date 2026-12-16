"""Retrieval benchmark on data/eval/eval_set.jsonl.

Compares four retrieval systems over the same chunks:
  * dense_e5_qdrant – multilingual-e5-small embeddings in Qdrant
  * dense_rerank    – dense top-20 reranked by a multilingual cross-encoder
                      (the configuration used by the application)
  * bm25            – lexical baseline
  * hybrid_rrf      – reciprocal rank fusion of dense + bm25

Writes results/retrieval_benchmark.json and results/retrieval_benchmark.csv.

Usage:
    python scripts/run_retrieval_benchmark.py
    python scripts/run_retrieval_benchmark.py --eval-set data/eval/eval_heldout.jsonl --name heldout
        # held-out questions, never used to tune the thresholds: the relevance
        # thresholds from .env are applied unchanged. Writes retrieval_benchmark_heldout.*
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, get_settings  # noqa: E402
from src.evaluation.dataset import load_eval_set  # noqa: E402
from src.evaluation.retrieval_eval import run_retrieval_benchmark  # noqa: E402
from src.ingestion.pipeline import load_chunks  # noqa: E402
from src.retrieval.lexical import BM25Retriever, reciprocal_rank_fusion  # noqa: E402
from src.retrieval.retriever import LegalRetriever  # noqa: E402

KS = (1, 3, 5, 10)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-set", type=Path, default=None, help="fichier JSONL de questions")
    parser.add_argument("--name", default=None, help="suffixe des fichiers de résultats")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    items = load_eval_set(args.eval_set) if args.eval_set else load_eval_set()
    stem = f"retrieval_benchmark_{args.name}" if args.name else "retrieval_benchmark"
    dense = LegalRetriever(settings)
    bm25 = BM25Retriever(load_chunks(settings.chunks_path))

    def hybrid(q: str, k: int):
        pool = max(k, 20)
        return reciprocal_rank_fusion([dense.dense_search(q, pool), bm25.search(q, pool)], k)

    systems = {
        "dense_e5_qdrant": lambda q, k: dense.dense_search(q, k),
        "bm25": lambda q, k: bm25.search(q, k),
        "hybrid_rrf": hybrid,
    }
    specs = {"dense_e5_qdrant": (lambda h: h.score, settings.min_relevance_score)}
    if dense.reranker is not None:
        systems["dense_rerank"] = lambda q, k: dense.semantic_search(q, k, rerank=True)
        specs["dense_rerank"] = (lambda h: h.rerank_score, settings.min_rerank_score)
    report = run_retrieval_benchmark(systems, items, ks=KS, score_specs=specs)
    report["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report["embedding_model"] = settings.embedding_model
    report["reranker_model"] = settings.reranker_model
    report["collection"] = settings.collection_name
    report["eval_set"] = str((args.eval_set or Path("data/eval/eval_set.jsonl")).as_posix())

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    with open(out_dir / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(out_dir / f"{stem}.csv", "w", encoding="utf-8", newline="") as f:
        cols = ["system"] + list(next(iter(report["systems"].values())).keys())
        cols = list(dict.fromkeys(cols + [c for s in report["systems"].values() for c in s]))
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for name, summary in report["systems"].items():
            writer.writerow({"system": name, **summary})

    headers = ["mrr"] + [f"{m}@{k}" for k in (1, 5, 10) for m in ("recall", "precision", "ndcg")]
    print(f"{'system':18}" + "".join(f"{h:>14}" for h in headers))
    for name, s in report["systems"].items():
        print(f"{name:18}" + "".join(f"{s[h]:>14.3f}" for h in headers))
    for name in specs:
        d = report["systems"][name]
        print(name, {k: v for k, v in d.items() if k.startswith(("top1", "relevance", "out_of", "in_scope"))})
    print(f"-> {out_dir / (stem + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
