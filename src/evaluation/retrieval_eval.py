"""Retrieval benchmark: Recall@K, Precision@K, Hit-rate@K, MRR, nDCG@K.

Also measures how well the similarity threshold separates in-scope questions
from out-of-scope ones (questions the COC cannot answer).
"""
from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence

from src.evaluation.dataset import EvalItem
from src.evaluation.metrics import evaluate_ranking

SearchFn = Callable[[str, int], list]  # (query, k) -> list[RetrievedArticle]


ScoreSpec = tuple[Callable[[object], float], float]  # (hit -> score, threshold)


def run_retrieval_benchmark(
    search_fns: dict[str, SearchFn],
    items: Sequence[EvalItem],
    ks: Sequence[int] = (1, 3, 5, 10),
    score_specs: dict[str, ScoreSpec] | None = None,
) -> dict:
    """Evaluate search functions on the in-scope questions.

    For systems listed in ``score_specs``, also report how the top-1 relevance
    score separates in-scope from out-of-scope questions at the given threshold
    (the "insufficient evidence" signal).
    """
    max_k = max(ks)
    score_specs = score_specs or {}
    in_scope = [i for i in items if i.in_scope]
    out_scope = [i for i in items if not i.in_scope]
    report: dict = {"n_questions_in_scope": len(in_scope), "n_questions_out_of_scope": len(out_scope),
                    "ks": list(ks), "systems": {}, "per_question": []}

    for name, search in search_fns.items():
        rows = []
        top1: dict[str, float] = {}
        for item in items:
            hits = search(item.question, max_k)
            if name in score_specs and hits:
                top1[item.id] = max(score_specs[name][0](h) for h in hits)
            if not item.in_scope:
                continue
            ranked = [h.article_id for h in hits]
            metrics = evaluate_ranking(ranked, set(item.expected_articles), ks)
            rows.append(metrics)
            report["per_question"].append({
                "system": name,
                "id": item.id,
                "question": item.question,
                "expected": item.expected_articles,
                "retrieved": ranked,
                "top1_relevance": round(top1[item.id], 4) if item.id in top1 else None,
                **{k: round(v, 4) for k, v in metrics.items()},
            })
        summary = {key: round(statistics.mean(r[key] for r in rows), 4) for key in rows[0]}
        if name in score_specs and out_scope:
            threshold = score_specs[name][1]
            s_in = [top1[i.id] for i in in_scope if i.id in top1]
            s_out = [top1[i.id] for i in out_scope if i.id in top1]
            summary.update({
                "relevance_threshold": threshold,
                "top1_relevance_in_scope_min": round(min(s_in), 4),
                "top1_relevance_in_scope_mean": round(statistics.mean(s_in), 4),
                "top1_relevance_out_of_scope_max": round(max(s_out), 4),
                "top1_relevance_out_of_scope_mean": round(statistics.mean(s_out), 4),
                "out_of_scope_flagged_rate": round(sum(x < threshold for x in s_out) / len(s_out), 4),
                "in_scope_false_alarm_rate": round(sum(x < threshold for x in s_in) / len(s_in), 4),
            })
        report["systems"][name] = summary
    return report
