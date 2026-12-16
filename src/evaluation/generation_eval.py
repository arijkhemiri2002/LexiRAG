"""Generation benchmark.

Two families of metrics:

* Deterministic, no judge needed:
  - ``expected_article_cited`` – an expected article is among the verified citations;
  - ``citation_precision`` – share of cited articles that were actually retrieved;
  - ``abstention`` – out-of-scope questions flagged as insufficient (correct refusals)
    and in-scope questions wrongly flagged (false alarms).
* RAGAS (LLM-as-judge): Faithfulness, Answer (Response) Relevancy and Context
  Recall (against the reference answer), on in-scope questions.
"""
from __future__ import annotations

import logging
import math
import statistics
from collections.abc import Sequence

from src.evaluation.dataset import EvalItem

logger = logging.getLogger(__name__)


def run_assistant_on_dataset(assistant, items: Sequence[EvalItem]) -> list[dict]:
    """Ask every question; never abort the whole run on a single failure."""
    records = []
    for n, item in enumerate(items, start=1):
        logger.info("[%d/%d] %s", n, len(items), item.question)
        rec = {"id": item.id, "category": item.category, "question": item.question,
               "expected_articles": item.expected_articles, "reference_answer": item.reference_answer,
               "in_scope": item.in_scope}
        try:
            ans = assistant.ask(item.question)
            rec.update(ans.to_dict())
            rec["contexts"] = ans.contexts
            rec["error"] = None
        except Exception as exc:  # noqa: BLE001 - recorded in the results
            logger.error("Échec sur %s : %s", item.id, exc)
            rec.update({"answer": "", "contexts": [], "sources": [], "error": str(exc)})
        records.append(rec)
    return records


def citation_and_abstention_metrics(records: list[dict]) -> dict:
    ok = [r for r in records if not r.get("error")]
    in_scope = [r for r in ok if r["in_scope"]]
    out_scope = [r for r in ok if not r["in_scope"]]

    def expected_cited(r: dict) -> bool:
        verified = set(r.get("verified_citations", []))
        for exp in r["expected_articles"]:
            if exp in verified:
                return True
            if "-" in exp:  # repealed range: any verified number inside counts
                lo, hi = map(int, exp.split("-"))
                if any(v.split()[0].isdigit() and lo <= int(v.split()[0]) <= hi for v in verified):
                    return True
        return False

    precisions = [
        len(r["verified_citations"]) / len(r["cited_articles"])
        for r in ok if r.get("cited_articles")
    ]
    retrieved_expected = [
        bool(set(r["expected_articles"]) & {s["article_id"] for s in r.get("sources", [])})
        for r in in_scope
    ]
    return {
        "n_answered": len(ok),
        "n_errors": len(records) - len(ok),
        "expected_article_retrieved_by_agent": _mean(retrieved_expected),
        "expected_article_cited": _mean([expected_cited(r) for r in in_scope]),
        "citation_precision": _mean(precisions),
        "answers_with_unverified_citations": _mean([bool(r.get("unverified_citations")) for r in ok]),
        "out_of_scope_flagged_insufficient": _mean([r["insufficient_evidence"] for r in out_scope]),
        "in_scope_flagged_insufficient": _mean([r["insufficient_evidence"] for r in in_scope]),
        "mean_tool_calls": _mean([len(r.get("tool_calls", [])) for r in ok]),
        "mean_latency_s": _mean([r.get("latency_s", 0.0) for r in ok]),
    }


def _mean(values: list) -> float | None:
    values = [float(v) for v in values]
    return round(statistics.mean(values), 4) if values else None


RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_recall")


def run_ragas(records: list[dict], judge_llm, embeddings, max_workers: int = 2,
              metrics: Sequence[str] = RAGAS_METRICS) -> tuple[dict, list[dict]]:
    """Compute RAGAS metrics on answered in-scope questions.

    Returns (aggregate scores, per-question scores).
    """
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, LLMContextRecall, ResponseRelevancy

    rows = [r for r in records if r["in_scope"] and not r.get("error") and r.get("answer")]
    if not rows:
        raise ValueError("Aucune réponse à évaluer avec RAGAS.")
    dataset = EvaluationDataset.from_list([
        {
            "user_input": r["question"],
            "response": r["answer"],
            "retrieved_contexts": r["contexts"] or [""],
            "reference": r["reference_answer"],
        }
        for r in rows
    ])
    # strictness=1: Answer Relevancy generates one question per answer instead of 3,
    # because some APIs (Groq) refuse several completions per request (n > 1).
    available = {"faithfulness": Faithfulness(), "answer_relevancy": ResponseRelevancy(strictness=1),
                 "context_recall": LLMContextRecall()}
    result = evaluate(
        dataset,
        metrics=[available[m] for m in metrics],
        llm=LangchainLLMWrapper(judge_llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
        run_config=RunConfig(max_workers=max_workers, timeout=240, max_retries=6, max_wait=90),
        raise_exceptions=False,
        show_progress=True,
    )
    df = result.to_pandas()
    metric_cols = [c for c in df.columns if c in {"faithfulness", "answer_relevancy", "context_recall"}]
    per_question = []
    for r, (_, row) in zip(rows, df.iterrows()):
        per_question.append({"id": r["id"], **{c: _clean(row[c]) for c in metric_cols}})
    return aggregate_ragas(per_question), per_question


def aggregate_ragas(per_question: list[dict]) -> dict:
    """Mean of each RAGAS metric over the questions it could score."""
    aggregate = {}
    for c in RAGAS_METRICS:
        vals = [p[c] for p in per_question if p.get(c) is not None]
        aggregate[c] = round(statistics.mean(vals), 4) if vals else None
        aggregate[f"{c}_n_scored"] = len(vals)
    aggregate["n_questions"] = len(per_question)
    return aggregate


def _clean(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else round(f, 4)
