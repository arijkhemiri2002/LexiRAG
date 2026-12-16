"""Persistent chat history: one JSON file per conversation.

Used by the Streamlit app so conversations survive a restart and can be
reopened from the sidebar. Each file holds the id, title, timestamps and the
full message list (questions, answers and their sources).
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path

_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
TITLE_MAX_CHARS = 60


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def make_title(first_question: str) -> str:
    text = " ".join(first_question.split())
    return text if len(text) <= TITLE_MAX_CHARS else text[: TITLE_MAX_CHARS - 1].rstrip() + "…"


class ConversationStore:
    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def _file(self, conv_id: str) -> Path:
        if not _ID_PATTERN.match(conv_id):  # ids are generated here; refuse anything else
            raise ValueError(f"identifiant de conversation invalide : {conv_id!r}")
        return self.directory / f"{conv_id}.json"

    def new(self) -> dict:
        now = _now()
        return {"id": uuid.uuid4().hex, "title": "Nouvelle conversation",
                "created_at": now, "updated_at": now, "messages": []}

    def save(self, conv: dict) -> None:
        """Write the conversation; an empty one is never written."""
        if not conv["messages"]:
            return
        if conv["title"] == "Nouvelle conversation":
            first = next((m["content"] for m in conv["messages"] if m["role"] == "user"), "")
            if first:
                conv["title"] = make_title(first)
        conv["updated_at"] = _now()
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._file(conv["id"])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(conv, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    def load(self, conv_id: str) -> dict | None:
        path = self._file(conv_id)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self) -> list[dict]:
        """Conversations, most recently updated first (without their messages)."""
        if not self.directory.exists():
            return []
        items = []
        for path in self.directory.glob("*.json"):
            try:
                conv = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue  # skip a damaged file rather than break the sidebar
            items.append({"id": conv["id"], "title": conv.get("title", "Sans titre"),
                          "updated_at": conv.get("updated_at", ""),
                          "n_messages": len(conv.get("messages", []))})
        return sorted(items, key=lambda c: c["updated_at"], reverse=True)

    def delete(self, conv_id: str) -> None:
        self._file(conv_id).unlink(missing_ok=True)
