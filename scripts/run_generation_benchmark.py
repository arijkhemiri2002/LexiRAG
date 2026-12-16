"""Generation benchmark: LLM + MCP tool calling on data/eval/eval_set.jsonl.

Requires an LLM API key (see .env.example). Writes:
  results/generation_answers.jsonl   – every answer with sources and citations
  results/generation_benchmark.json  – aggregate metrics (citations, abstention, RAGAS)
  results/ragas_scores.csv           – per-question RAGAS scores

Usage:
    python scripts/run_generation_benchmark.py              # full run
    python scripts/run_generation_benchmark.py --limit 5    # quick check
    python scripts/run_generation_benchmark.py --skip-ragas # no LLM-as-judge
    python scripts/run_generation_benchmark.py --ragas-only # reuse saved answers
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
from src.evaluation.generation_eval import (  # noqa: E402
    citation_and_abstention_metrics,
    run_assistant_on_dataset,
    run_ragas,
)
from src.generation.llm import DEFAULT_MODELS, LLMConfigError, get_chat_model  # noqa: E402

OUT = PROJECT_ROOT / "results"
ANSWERS = OUT / "generation_answers.jsonl"


class SymmetricE5:
    """E5 with the "query: " prefix on both sides: Answer Relevancy compares the
    user question with questions generated from the answer (query vs query)."""

    def __init__(self, base):
        self.base = base

    def embed_query(self, text):
        return self.base.embed_query(text)

    def embed_documents(self, texts):
        return [self.base.embed_query(t) for t in texts]

    async def aembed_query(self, text):
        return self.embed_query(text)

    async def aembed_documents(self, texts):
        return self.embed_documents(texts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--ragas-only", action="store_true", help="évaluer les réponses déjà générées")
    parser.add_argument("--workers", type=int, default=2, help="appels RAGAS en parallèle")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "mcp", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = get_settings()
    try:
        llm = get_chat_model(settings)
    except LLMConfigError as exc:
        print(f"[ERREUR] LLM non configuré : {exc}\nLe benchmark de génération nécessite une clé API.")
        return 2
    OUT.mkdir(exist_ok=True)

    if args.ragas_only:
        with open(ANSWERS, encoding="utf-8") as f:
            records = [json.loads(line) for line in f]
    else:
        from src.generation.agent import LegalAssistant
        from src.generation.mcp_client import MCPToolClient

        items = load_eval_set()[: args.limit] if args.limit else load_eval_set()
        with MCPToolClient() as mcp_client:
            assistant = LegalAssistant(mcp_client, llm=llm, settings=settings)
            records = run_assistant_on_dataset(assistant, items)
        with open(ANSWERS, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    model_name = f"{settings.llm_provider}:{settings.llm_model or DEFAULT_MODELS[settings.llm_provider]}"
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "llm": model_name,
        "n_questions": len(records),
        "citation_and_abstention": citation_and_abstention_metrics(records),
    }

    if not args.skip_ragas:
        from src.retrieval.embeddings import get_embeddings

        emb = SymmetricE5(get_embeddings(settings.embedding_model, settings.embedding_device))
        try:
            aggregate, per_q = run_ragas(records, llm, emb, max_workers=args.workers)
            report["ragas"] = {"judge_llm": model_name, **aggregate}
            with open(OUT / "ragas_scores.csv", "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(per_q[0].keys()))
                writer.writeheader()
                writer.writerows(per_q)
        except Exception as exc:  # noqa: BLE001 - report instead of crashing
            logging.exception("RAGAS a échoué")
            report["ragas"] = {"error": str(exc)}

    with open(OUT / "generation_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
