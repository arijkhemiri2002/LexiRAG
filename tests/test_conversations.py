import pytest

from src.conversations import TITLE_MAX_CHARS, ConversationStore, make_title


def _turn(question: str) -> list[dict]:
    return [{"role": "user", "content": question},
            {"role": "assistant", "content": "réponse", "result": {"sources": []}}]


def test_empty_conversation_is_not_saved(tmp_path):
    store = ConversationStore(tmp_path / "convs")
    store.save(store.new())
    assert store.list() == []


def test_save_load_list_delete(tmp_path):
    store = ConversationStore(tmp_path)
    first = store.new()
    first["messages"] += _turn("Quel est l'âge de la majorité ?")
    store.save(first)
    second = store.new()
    second["messages"] += _turn("Délai des vices cachés ?")
    store.save(second)
    second["messages"] += _turn("Et pour un immeuble ?")
    store.save(second)

    listed = store.list()
    assert {c["id"] for c in listed} == {first["id"], second["id"]}
    assert {c["title"] for c in listed} == {"Quel est l'âge de la majorité ?", "Délai des vices cachés ?"}

    loaded = store.load(second["id"])
    assert len(loaded["messages"]) == 4 and loaded["messages"][2]["content"] == "Et pour un immeuble ?"

    store.delete(first["id"])
    assert [c["id"] for c in store.list()] == [second["id"]]
    assert store.load(first["id"]) is None


def test_long_title_is_shortened():
    title = make_title("mot " * 50)
    assert len(title) == TITLE_MAX_CHARS and title.endswith("…")


def test_invalid_id_is_refused(tmp_path):
    store = ConversationStore(tmp_path)
    with pytest.raises(ValueError):
        store.load("../../.env")


def test_damaged_file_is_skipped(tmp_path):
    (tmp_path / ("0" * 32 + ".json")).write_text("{pas du json", encoding="utf-8")
    assert ConversationStore(tmp_path).list() == []
