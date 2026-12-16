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
    python scripts/run_generation_benchmark.py --ids q37 --skip-ragas       # rerun one question
    python scripts/run_generation_benchmark.py --ragas-only --ragas-metrics answer_relevancy
    python scripts/run_generation_benchmark.py --sample 14 --judge-model openai/gpt-oss-120b
        # 14 in-scope questions drawn at random (fixed seed) + all out-of-scope ones,
        # judged by a different model than the one that answers

With a free API tier the daily request quota limits how many questions can be run
in one go (an answer takes 2 to 4 LLM calls, RAGAS about 5 judge calls per answer).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, get_settings  # noqa: E402
from src.evaluation.dataset import load_eval_set  # noqa: E402
from src.evaluation.generation_eval import (  # noqa: E402
    citation_and_abstention_metrics,
    run_assistant_on_dataset,
    RAGAS_METRICS,
    aggregate_ragas,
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


def select_items(items, sample: int | None, seed: int):
    """All items, or ``sample`` in-scope items drawn at random plus every out-of-scope one."""
    if not sample:
        return items
    in_scope = [i for i in items if i.in_scope]
    drawn = set(i.id for i in random.Random(seed).sample(in_scope, min(sample, len(in_scope))))
    return [i for i in items if i.id in drawn or not i.in_scope]


def make_judge(settings, judge_model: str | None):
    """RAGAS judge: the answering model, or another one (preferably, to avoid self-grading)."""
    if not judge_model:
        return get_chat_model(settings), f"{settings.llm_provider}:{settings.llm_model or DEFAULT_MODELS[settings.llm_provider]}"
    if settings.llm_provider == "groq":
        from langchain_groq import ChatGroq

        extra = {"reasoning_effort": "low"} if judge_model.startswith("openai/gpt-oss") else {}
        judge = ChatGroq(model=judge_model, temperature=0, max_tokens=4096, max_retries=6, **extra)
    else:
        judge = get_chat_model(dataclasses.replace(settings, llm_model=judge_model, llm_max_output_tokens=4096))
    return judge, f"{settings.llm_provider}:{judge_model}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-ragas", action="store_true")
    parser.add_argument("--ragas-only", action="store_true", help="évaluer les réponses déjà générées")
    parser.add_argument("--workers", type=int, default=2, help="appels RAGAS en parallèle")
    parser.add_argument("--sample", type=int, default=None,
                        help="nombre de questions pertinentes tirées au hasard (+ toutes les hors sujet)")
    parser.add_argument("--seed", type=int, default=42, help="graine du tirage")
    parser.add_argument("--judge-model", default=None,
                        help="modèle juge pour RAGAS (défaut : le même que le LLM évalué)")
    parser.add_argument("--ids", default=None,
                        help="relancer seulement ces questions (ex. q18,q37), fusionnées aux résultats existants")
    parser.add_argument("--ragas-metrics", default=None,
                        help="métriques RAGAS à (re)calculer, ex. answer_relevancy ; les autres scores sont gardés")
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

    ids = [i.strip() for i in args.ids.split(",")] if args.ids else None
    ragas_metrics = [m.strip() for m in args.ragas_metrics.split(",")] if args.ragas_metrics else list(RAGAS_METRICS)
    partial = bool(ids) or ragas_metrics != list(RAGAS_METRICS)  # merge into the previous results
    previous = {}
    if partial and (OUT / "generation_benchmark.json").exists():
        previous = json.loads((OUT / "generation_benchmark.json").read_text(encoding="utf-8"))

    saved = []
    if ANSWERS.exists() and (args.ragas_only or ids):
        with open(ANSWERS, encoding="utf-8") as f:
            saved = [json.loads(line) for line in f]
    if args.ragas_only:
        records = saved
    else:
        from src.generation.agent import LegalAssistant
        from src.generation.mcp_client import MCPToolClient

        items = load_eval_set()
        items = [i for i in items if i.id in ids] if ids else select_items(items, args.sample, args.seed)
        items = items[: args.limit] if args.limit else items
        with MCPToolClient() as mcp_client:
            assistant = LegalAssistant(mcp_client, llm=llm, settings=settings)
            fresh = run_assistant_on_dataset(assistant, items)
        by_id = {r["id"]: r for r in fresh}
        records = [by_id.pop(r["id"], r) for r in saved] + list(by_id.values()) if ids else fresh
        with open(ANSWERS, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    model_name = f"{settings.llm_provider}:{settings.llm_model or DEFAULT_MODELS[settings.llm_provider]}"
    if args.sample:
        selection = (f"{args.sample} questions pertinentes tirées au hasard (graine {args.seed}) "
                     "+ toutes les questions hors sujet")
    else:
        selection = previous.get("selection", "jeu complet")
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "llm": model_name,
        "n_questions": len(records),
        "question_ids": [r["id"] for r in records],
        "selection": selection,
        "n_errors": sum(1 for r in records if r.get("error")),
        "citation_and_abstention": citation_and_abstention_metrics(records),
    }
    if previous.get("ragas") and args.skip_ragas:
        report["ragas"] = previous["ragas"]

    if not args.skip_ragas:
        from src.retrieval.embeddings import get_embeddings

        emb = SymmetricE5(get_embeddings(settings.embedding_model, settings.embedding_device))
        targets = [r for r in records if r["id"] in ids] if ids else records
        try:
            judge, judge_name = make_judge(settings, args.judge_model)
            _, per_q = run_ragas(targets, judge, emb, max_workers=args.workers, metrics=ragas_metrics)
            scores_path = OUT / "ragas_scores.csv"
            merged: dict[str, dict] = {}
            if partial and scores_path.exists():
                with open(scores_path, encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        merged[row["id"]] = {"id": row["id"], **{m: (float(row[m]) if row.get(m) else None)
                                                                  for m in RAGAS_METRICS}}
            for row in per_q:  # new scores replace the old ones, metric by metric
                cur = merged.setdefault(row["id"], {"id": row["id"], **{m: None for m in RAGAS_METRICS}})
                cur.update({m: row[m] for m in ragas_metrics if m in row})
            per_q_all = list(merged.values())
            report["ragas"] = {"judge_llm": judge_name, "answer_relevancy_strictness": 1,
                               **aggregate_ragas(per_q_all)}
            with open(scores_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["id", *RAGAS_METRICS])
                writer.writeheader()
                writer.writerows(per_q_all)
        except Exception as exc:  # noqa: BLE001 - report instead of crashing
            logging.exception("RAGAS a échoué")
            report["ragas"] = {"error": str(exc)}

    with open(OUT / "generation_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
