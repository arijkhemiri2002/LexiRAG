"""Multilingual behaviour: language detection, prompts, citations in Arabic,
follow-up suggestions, and the agent loop with a question in English or Arabic."""
import pytest
from langchain_core.messages import AIMessage, SystemMessage

from src.config import Settings
from src.generation.agent import LegalAssistant
from src.generation.citations import extract_citations, verify_citations
from src.generation.language import detect_language, is_rtl
from src.generation.prompts import (
    SYSTEM_PROMPT,
    build_system_prompt,
    final_answer_instruction,
    has_insufficient_marker,
    split_suggestions,
)
from tests.fakes import FakeMCPClient, ScriptedChatModel, make_article, tool_call

ART_7 = make_article("7", "Est majeur ... tout individu âgé de vingt ans révolus.")
SEARCH_OK = {"query": "q", "evidence_is_weak": False, "articles": [ART_7, make_article("5", "Sont incapables...")]}


# --------------------------------------------------------------------------- detection
@pytest.mark.parametrize("text, expected", [
    ("Quel est le délai de prescription de droit commun ?", "fr"),
    ("Quel est le delai de prescription en matiere de vente", "fr"),  # no accents
    ("Que dit l'article 690 du COC ?", "fr"),
    ("À quel âge devient-on majeur ?", "fr"),
    ("What is the general limitation period?", "en"),
    ("What does article 690 of the COC say?", "en"),
    ("Can a minor sign a contract under Tunisian law?", "en"),
    ("ما هي مدة التقادم العامة؟", "ar"),
    ("ماذا ينص الفصل 690 من مجلة الالتزامات والعقود؟", "ar"),
    ("هل يجوز للقاصر إبرام عقد بيع؟ (COC)", "ar"),  # a Latin acronym does not change the language
    ("", "fr"),
    ("690 ?", "fr"),
])
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_only_arabic_is_right_to_left():
    assert is_rtl("ar") and not is_rtl("fr") and not is_rtl("en") and not is_rtl(None)


# --------------------------------------------------------------------------- prompts
def test_french_prompt_keeps_the_original_rules():
    prompt = build_system_prompt("fr")
    assert prompt == SYSTEM_PROMPT
    assert "Réponds en français" in prompt
    assert "« (article 242 du COC) »" in prompt and "« Informations insuffisantes : »" in prompt
    assert "TOUJOURS en français" not in prompt  # no extra language rules for French
    assert final_answer_instruction("fr").endswith("sans appeler d'autre outil.")


@pytest.mark.parametrize("lang, name, marker, citation", [
    ("en", "Réponds en anglais", "« Insufficient information : »", "(Article 242 of the COC)"),
    ("ar", "Réponds en arabe standard", "« معلومات غير كافية : »", "(الفصل 242 من مجلة الالتزامات والعقود)"),
])
def test_foreign_prompt_answers_in_language_but_searches_in_french(lang, name, marker, citation):
    prompt = build_system_prompt(lang)
    assert name in prompt and marker in prompt and citation in prompt
    assert "`search_legal_articles` sont TOUJOURS en français" in prompt
    assert "traduction française complète et fidèle" in prompt and "pas une liste de mots-clés" in prompt
    assert "sans le \ntraduire ni le modifier" in prompt or "sans le traduire ni le modifier" in prompt
    assert "chiffres 0-9" in prompt
    assert "Réponds en" in final_answer_instruction(lang)


def test_unknown_language_falls_back_to_french():
    assert build_system_prompt("de") == SYSTEM_PROMPT


def test_every_prompt_asks_for_follow_up_questions():
    for lang in ("fr", "en", "ar"):
        assert "SUGGESTIONS" in build_system_prompt(lang)


def test_insufficient_marker_in_any_language():
    assert has_insufficient_marker("Informations insuffisantes : le COC ne traite pas du droit pénal.")
    assert has_insufficient_marker("Insufficient information: the COC does not cover criminal law.")
    assert has_insufficient_marker("معلومات غير كافية : لا تتناول المجلة القانون الجزائي.")
    assert not has_insufficient_marker("La majorité est fixée à vingt ans (article 7 du COC).")


# --------------------------------------------------------------------------- suggestions
def test_split_suggestions():
    text = ("La majorité est à vingt ans (article 7 du COC).\n\n_Ceci n'est pas un avis juridique._\n\n"
            "SUGGESTIONS\n- Un mineur peut-il commercer ?\n- Qu'est-ce que l'émancipation ?\n"
            "- Quels actes sont nuls ?\n- Une quatrième ?")
    answer, suggestions = split_suggestions(text)
    assert answer == "La majorité est à vingt ans (article 7 du COC).\n\n_Ceci n'est pas un avis juridique._"
    assert suggestions == ["Un mineur peut-il commercer ?", "Qu'est-ce que l'émancipation ?",
                           "Quels actes sont nuls ?"]  # at most 3


@pytest.mark.parametrize("header", ["**SUGGESTIONS**", "### Suggestions", "SUGGESTIONS :", "\n---\nSUGGESTIONS"])
def test_split_suggestions_tolerates_formatting(header):
    answer, suggestions = split_suggestions(f"Réponse.\n{header}\n1. Première ?\n2) Deuxième ?")
    assert answer == "Réponse."
    assert suggestions == ["Première ?", "Deuxième ?"]


def test_answer_without_suggestions_is_unchanged():
    text = "Réponse sans suggestion. Les suggestions viendront plus tard."
    assert split_suggestions(text) == (text, [])


def test_arabic_suggestions():
    answer, suggestions = split_suggestions("الجواب (الفصل 7 من مجلة الالتزامات والعقود).\nSUGGESTIONS\n- ما هو سن الرشد؟")
    assert answer == "الجواب (الفصل 7 من مجلة الالتزامات والعقود)."
    assert suggestions == ["ما هو سن الرشد؟"]


# --------------------------------------------------------------------------- citations
def test_arabic_and_english_citations_are_extracted():
    assert extract_citations("(الفصل 242 من مجلة الالتزامات والعقود)") == ["242"]
    assert extract_citations("طبقا للفصل ٢٤٢ والفصل 93 مكرر") == ["242", "93 bis"]  # Eastern digits, bis
    assert extract_citations("الفصول 5 و7 و 9 من المجلة") == ["5", "7", "9"]
    assert extract_citations("الفصلين 242 و243") == ["242", "243"]
    assert extract_citations("See Article 242 of the COC and Articles 5, 7 and 9.") == ["242", "5", "7", "9"]
    assert extract_citations("بدون أي إحالة على فصل") == []


def test_arabic_citations_are_verified_against_retrieved_articles():
    check = verify_citations("سن الرشد عشرون سنة (الفصل 7 من مجلة الالتزامات والعقود) والفصل 1200.", {"7", "5"})
    assert check.verified == ["7"] and check.unverified == ["1200"]


# --------------------------------------------------------------------------- agent
def _assistant(script, search_result=SEARCH_OK):
    llm = ScriptedChatModel(script=script, calls=[], tool_choices=[])
    mcp = FakeMCPClient(search_result)
    return LegalAssistant(mcp, llm=llm, settings=Settings()), llm, mcp


def test_arabic_question_answer_in_arabic_with_french_search():
    def script(messages, i):
        if i == 0:
            return tool_call("search_legal_articles", {"query": "À quel âge devient-on majeur ?"})
        return AIMessage(content="سن الرشد عشرون سنة كاملة (الفصل 7 من مجلة الالتزامات والعقود).\n\n"
                                 "SUGGESTIONS\n- هل يمكن للقاصر أن يتاجر؟\n- ما هي آثار القصور؟")

    assistant, llm, mcp = _assistant(script)
    question = "في أي سن يصبح الشخص راشدا؟"
    ans = assistant.ask(question)

    system = llm.calls[0][0]
    assert isinstance(system, SystemMessage) and "Réponds en arabe standard" in system.content
    assert ans.language == "ar"
    # the relevance check uses the French search written by the model, not the Arabic question
    check = mcp.invocations[-1]
    assert check["id"].startswith("app_evidence_check_")
    assert check["args"] == {"query": "À quel âge devient-on majeur ?"}
    assert ans.citation_check.verified == ["7"] and not ans.insufficient_evidence
    assert ans.answer == "سن الرشد عشرون سنة كاملة (الفصل 7 من مجلة الالتزامات والعقود)."
    assert ans.suggestions == ["هل يمكن للقاصر أن يتاجر؟", "ما هي آثار القصور؟"]
    assert ans.to_dict()["language"] == "ar" and len(ans.to_dict()["suggestions"]) == 2
    assert ans.sources[0]["text"] == ART_7["text"]  # article text kept as in the corpus (French)


def test_english_question_flagged_insufficient_with_english_marker():
    weak = {"query": "q", "evidence_is_weak": True, "articles": [make_article("983", "khoulou", rerank=-2.5)]}

    def script(messages, i):
        if i == 0:
            return tool_call("search_legal_articles", {"query": "durée de la garde à vue"})
        return AIMessage(content="Insufficient information: the COC does not deal with police custody.")

    assistant, llm, mcp = _assistant(script, weak)
    ans = assistant.ask("How long can the police keep someone in custody?")
    assert ans.language == "en"
    assert "Réponds en anglais" in llm.calls[0][0].content
    # English: the relevance check runs on the question itself (same score scale as French)
    assert mcp.invocations[-1]["args"] == {"query": "How long can the police keep someone in custody?"}
    assert ans.insufficient_evidence
    assert any("ne suffisent pas" in r for r in ans.insufficiency_reasons)  # model's own statement
    assert not any("ne cite aucun article" in r for r in ans.insufficiency_reasons)


def test_french_question_unchanged_behaviour():
    def script(messages, i):
        if i == 0:
            return tool_call("search_legal_articles", {"query": "âge de la majorité"})
        return AIMessage(content="La majorité est fixée à vingt ans révolus (article 7 du COC).")

    assistant, llm, mcp = _assistant(script)
    ans = assistant.ask("À quel âge est-on majeur ?")
    assert llm.calls[0][0].content == SYSTEM_PROMPT
    assert ans.language == "fr" and ans.suggestions == []
    assert mcp.invocations[-1]["args"] == {"query": "À quel âge est-on majeur ?"}  # check on the question


def test_arabic_question_with_application_fallback_search():
    """Provider rejects the forced tool call: the app searches with the question itself,
    and the relevance check falls back to it too (no French query is available)."""
    def script(messages, i):
        if i == 0:
            raise RuntimeError("Error code: 400 - tool_use_failed")
        return AIMessage(content="سن الرشد عشرون سنة (الفصل 7 من مجلة الالتزامات والعقود).")

    assistant, _, mcp = _assistant(script)
    question = "في أي سن يصبح الشخص راشدا؟"
    ans = assistant.ask(question)
    assert mcp.invocations[-1]["args"] == {"query": question}
    assert ans.citation_check.verified == ["7"]
