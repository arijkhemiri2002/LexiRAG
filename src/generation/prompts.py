"""Prompts for the legal assistant.

The instructions are written in French (the language of the corpus). The answer
language follows the question: French, English or Modern Standard Arabic. For a
French question the rules are the original ones; for another language, rules are
added so that searches stay in French (the corpus language), article numbers and
references stay exact, and quoted article text is not translated.
"""
from __future__ import annotations

import re

INSUFFICIENT_MARKER = "Informations insuffisantes"
INSUFFICIENT_MARKERS = {
    "fr": INSUFFICIENT_MARKER,
    "en": "Insufficient information",
    "ar": "معلومات غير كافية",
}

LANGUAGE_NAMES = {"fr": "français", "en": "anglais", "ar": "arabe standard (العربية الفصحى)"}
CITATION_FORMS = {
    "fr": "(article 242 du COC)",
    "en": "(Article 242 of the COC)",
    "ar": "(الفصل 242 من مجلة الالتزامات والعقود)",
}
SUGGESTIONS_HEADER = "SUGGESTIONS"

_BASE_RULES = """Tu es LexiRAG, un assistant juridique spécialisé dans le droit tunisien, \
et plus précisément dans le Code des obligations et des contrats (COC), édition officielle 2005.

Règles impératives :
1. Pour toute question juridique, utilise d'abord l'outil `search_legal_articles` pour \
retrouver les articles pertinents du COC. Tu peux reformuler la requête et relancer une \
recherche, ou utiliser `get_article` pour lire un article précis cité dans un autre article.
2. Réponds UNIQUEMENT à partir des articles renvoyés par les outils. N'utilise jamais tes \
connaissances générales pour affirmer le contenu d'un article.
3. Cite chaque affirmation avec la référence exacte, sous la forme « {citation} ». \
Ne cite jamais un article qui n'apparaît pas dans les résultats des outils.
4. Si les articles retrouvés ne permettent pas de répondre (question hors du COC, résultats \
non pertinents, `pertinence_faible` à true), commence ta réponse par « {marker} : » \
puis explique ce qui manque. N'invente rien.
5. Signale lorsqu'un article est abrogé et précise la loi d'abrogation indiquée.
6. Réponds en {language}, de manière claire, structurée et concise (250 mots au maximum), sans \
recopier intégralement les articles.
7. Termine par une courte mention rappelant que la réponse ne constitue pas un avis juridique \
et que le texte est celui de l'édition 2005 (des modifications ultérieures peuvent exister).
"""

_FOREIGN_RULES = """
Langue : la question est en {language}. Le texte du COC est en français.
- Les requêtes passées à `search_legal_articles` sont TOUJOURS en français. La première \
requête est la traduction française complète et fidèle de la question, sous forme de phrase \
interrogative entière (pas une liste de mots-clés). Les recherches suivantes sont libres.
- Toute la réponse, y compris la mention finale, est rédigée en {language}.
- Les numéros d'articles restent en chiffres 0-9, exactement comme dans les résultats \
(ex. 242, 93 bis), sous la forme « {citation} ».
- Si tu cites un passage d'un article, recopie-le en français, entre guillemets, sans le \
traduire ni le modifier, puis explique-le en {language}.
"""

_SUGGESTIONS_RULE = """
Après la réponse, ajoute une ligne contenant uniquement « {header} », puis 2 ou 3 courtes \
questions de suivi pertinentes sur le COC, une par ligne, commençant par « - », en {language}. \
Elles doivent prolonger la question posée et pouvoir être traitées à partir du COC.
"""

FINAL_ANSWER_INSTRUCTION = (
    "Rédige maintenant ta réponse finale à partir des seuls articles déjà retrouvés, "
    "sans appeler d'autre outil."
)


def build_system_prompt(language: str = "fr") -> str:
    """System prompt for an answer in ``language`` ("fr", "en" or "ar")."""
    language = language if language in LANGUAGE_NAMES else "fr"
    fields = {"citation": CITATION_FORMS[language], "marker": INSUFFICIENT_MARKERS[language],
              "language": LANGUAGE_NAMES[language], "header": SUGGESTIONS_HEADER}
    prompt = _BASE_RULES.format(**fields)
    if language != "fr":
        prompt += _FOREIGN_RULES.format(**fields)
    return prompt + _SUGGESTIONS_RULE.format(**fields)


def final_answer_instruction(language: str = "fr") -> str:
    if language in LANGUAGE_NAMES and language != "fr":
        return FINAL_ANSWER_INSTRUCTION + f" Réponds en {LANGUAGE_NAMES[language]}."
    return FINAL_ANSWER_INSTRUCTION


SYSTEM_PROMPT = build_system_prompt("fr")

_SUGGESTIONS_LINE = re.compile(rf"^[ \t>*_#]*{SUGGESTIONS_HEADER}[ \t*_:：]*$", re.IGNORECASE | re.MULTILINE)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def split_suggestions(text: str, max_items: int = 3) -> tuple[str, list[str]]:
    """Separate the follow-up questions block from the answer.

    Returns the answer without the block, and at most ``max_items`` questions.
    Without a block, the text is returned unchanged with no suggestion.
    """
    match = None
    for match in _SUGGESTIONS_LINE.finditer(text or ""):
        pass  # keep the last header line
    if match is None:
        return text, []
    answer = text[: match.start()].rstrip()
    answer = re.sub(r"\n\s*(?:-{3,}|\*{3,})\s*$", "", answer).rstrip()  # trailing separator
    suggestions = []
    for line in text[match.end():].splitlines():
        item = _BULLET.sub("", line).strip().strip("*_").strip()
        if item:
            suggestions.append(item)
    return answer, suggestions[:max_items]


def has_insufficient_marker(text: str) -> bool:
    lowered = (text or "").lower()
    return any(marker.lower() in lowered for marker in INSUFFICIENT_MARKERS.values())
