"""Multilingual check on data/eval/eval_multilingual.jsonl (FR / EN / Arabic versions
of the same held-out questions). English and Arabic translations were written for
the project; they are not official translations.

Two parts:

* ``--retrieval`` (no LLM): rank of the expected article when the question is sent
  *as is* to the retriever, per language. Shows why searches must be in French.
* default (LLM + MCP): the full assistant. For each answer: detected language,
  language of the answer, language of the searches written by the model, expected
  article retrieved / cited, citation check, insufficient-evidence flag, follow-up
  suggestions. Uses the LLM API quota (2 to 4 calls per question).

Writes results/multilingual_retrieval.json, or results/multilingual_answers.jsonl
and results/multilingual_check.json.

Usage:
    python scripts/run_multilingual_check.py --retrieval
    python scripts/run_multilingual_check.py --ids h01-en,h01-ar,o01-ar --pause 20
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, get_settings  # noqa: E402
from src.generation.language import detect_language  # noqa: E402

DATASET = PROJECT_ROOT / "data/eval/eval_multilingual.jsonl"
OUT = PROJECT_ROOT / "results"


def load_items() -> list[dict]:
    with open(DATASET, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieval_check(items: list[dict]) -> dict:
    from src.retrieval.retriever import LegalRetriever

    retriever = LegalRetriever()
    per_lang: dict[str, dict] = defaultdict(lambda: {"n_in_scope": 0, "r1": 0, "r5": 0, "r10": 0,
                                                     "false_alarms": 0, "n_out_of_scope": 0, "oos_flagged": 0})
    rows = []
    for item in items:
        res = retriever.search(item["question"], k=10)
        ids = [r.article_id for r in res]
        weak = retriever.evidence_is_weak(res)
        s = per_lang[item["lang"]]
        row = {"id": item["id"], "lang": item["lang"], "weak": weak,
               "top_rerank": res[0].rerank_score if res else None}
        if item["expected_articles"]:
            exp = item["expected_articles"][0]
            rank = ids.index(exp) + 1 if exp in ids else None
            row["rank"] = rank
            s["n_in_scope"] += 1
            s["r1"] += rank == 1
            s["r5"] += bool(rank and rank <= 5)
            s["r10"] += rank is not None
            s["false_alarms"] += weak
        else:
            s["n_out_of_scope"] += 1
            s["oos_flagged"] += weak
        rows.append(row)
    return {"mode": "question envoyée telle quelle au moteur de recherche (sans LLM)",
            "per_language": dict(per_lang), "per_question": rows}


def answer_check(items: list[dict], pause: float) -> list[dict]:
    from src.generation.agent import LegalAssistant
    from src.generation.mcp_client import MCPToolClient

    records = []
    with MCPToolClient() as mcp:
        assistant = LegalAssistant(mcp, settings=get_settings())
        for n, item in enumerate(items, start=1):
            if n > 1 and pause:
                time.sleep(pause)  # tokens-per-minute limit of free API tiers
            logging.info("[%d/%d] %s", n, len(items), item["id"])
            rec = {k: item[k] for k in ("id", "lang", "question", "expected_articles")}
            try:
                ans = assistant.ask(item["question"])
            except Exception as exc:  # noqa: BLE001 - recorded
                rec["error"] = str(exc)
                records.append(rec)
                continue
            d = ans.to_dict()
            searches = [c["args"].get("query", "") for c in ans.tool_calls if c["name"] == "search_legal_articles"]
            retrieved = {s["article_id"] for s in ans.sources}
            rec.update({
                "error": None,
                "detected_language": ans.language,
                "answer_language": detect_language(ans.answer),
                "search_queries": searches,
                "search_languages": [detect_language(q) for q in searches],
                "expected_retrieved": any(a in retrieved for a in item["expected_articles"]),
                "expected_cited": any(a in d["verified_citations"] for a in item["expected_articles"]),
                "suggestion_languages": [detect_language(s) for s in ans.suggestions],
                **{k: d[k] for k in ("answer", "suggestions", "cited_articles", "verified_citations",
                                     "unverified_citations", "insufficient_evidence", "insufficiency_reasons",
                                     "latency_s")},
            })
            records.append(rec)
    return records


def summarize(records: list[dict]) -> dict:
    ok = [r for r in records if not r.get("error")]
    in_scope = [r for r in ok if r["expected_articles"]]
    oos = [r for r in ok if not r["expected_articles"]]
    return {
        "n_questions": len(records),
        "n_errors": len(records) - len(ok),
        "language_detected_correctly": sum(r["detected_language"] == r["lang"] for r in ok),
        "answer_in_question_language": sum(r["answer_language"] == r["lang"] for r in ok),
        "all_searches_in_french": sum(all(lang == "fr" for lang in r["search_languages"]) for r in ok),
        "in_scope": len(in_scope),
        "expected_article_retrieved": sum(r["expected_retrieved"] for r in in_scope),
        "expected_article_cited": sum(r["expected_cited"] for r in in_scope),
        "in_scope_flagged_insufficient": sum(r["insufficient_evidence"] for r in in_scope),
        "out_of_scope": len(oos),
        "out_of_scope_flagged_insufficient": sum(r["insufficient_evidence"] for r in oos),
        "answers_with_unverified_citations": sum(bool(r["unverified_citations"]) for r in ok),
        "answers_with_2_or_3_suggestions": sum(2 <= len(r["suggestions"]) <= 3 for r in ok),
        "suggestions_in_question_language": sum(
            bool(r["suggestion_languages"]) and all(lang == r["lang"] for lang in r["suggestion_languages"])
            for r in ok),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval", action="store_true", help="recherche seule, sans LLM")
    parser.add_argument("--ids", default=None, help="identifiants séparés par des virgules")
    parser.add_argument("--pause", type=float, default=0, help="secondes entre deux questions")
    parser.add_argument("--name", default="", help="suffixe des fichiers de résultats (ex. run2)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "mcp", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    items = load_items()
    if args.ids:
        wanted = [i.strip() for i in args.ids.split(",")]
        items = [i for i in items if i["id"] in wanted]
    OUT.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if args.retrieval:
        report = {"created_at": stamp, "dataset": DATASET.name, **retrieval_check(items)}
        path = OUT / "multilingual_retrieval.json"
    else:
        records = answer_check(items, args.pause)
        suffix = f"_{args.name}" if args.name else ""
        with open(OUT / f"multilingual_answers{suffix}.jsonl", "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        settings = get_settings()
        report = {"created_at": stamp, "dataset": DATASET.name, "llm": settings.llm_model or "défaut",
                  "question_ids": [r["id"] for r in records], **summarize(records)}
        path = OUT / f"multilingual_check{suffix}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_question"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
