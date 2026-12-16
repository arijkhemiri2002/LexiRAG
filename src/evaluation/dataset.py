"""Evaluation dataset loading."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from src.config import PROJECT_ROOT

DEFAULT_EVAL_SET = PROJECT_ROOT / "data/eval/eval_set.jsonl"


@dataclass
class EvalItem:
    id: str
    question: str
    expected_articles: list[str]
    reference_answer: str
    category: str

    @property
    def in_scope(self) -> bool:
        return bool(self.expected_articles)


def load_eval_set(path: Path = DEFAULT_EVAL_SET) -> list[EvalItem]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                items.append(
                    EvalItem(
                        id=row["id"],
                        question=row["question"],
                        expected_articles=[str(a) for a in row["expected_articles"]],
                        reference_answer=row["reference_answer"],
                        category=row.get("category", ""),
                    )
                )
            except KeyError as exc:
                raise ValueError(f"{path}:{line_no} champ manquant {exc}") from exc
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Identifiants de questions dupliqués dans le jeu d'évaluation.")
    return items
