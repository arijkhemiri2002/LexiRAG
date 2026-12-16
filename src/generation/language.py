"""Language of a question: French, English or Modern Standard Arabic.

A small rule-based detector, with no extra dependency: questions are short, and
general-purpose detectors are unreliable on a dozen words that share legal
vocabulary between French and English. Arabic is recognised by its script;
French and English by their most frequent words. When in doubt: French, the
language of the corpus and of the interface.
"""
from __future__ import annotations

import re

DEFAULT_LANGUAGE = "fr"
SUPPORTED_LANGUAGES = ("fr", "en", "ar")

_ARABIC_LETTER = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
_LATIN_LETTER = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
_WORD = re.compile(r"[a-zà-öø-ÿ]+")

_FRENCH_WORDS = frozenset("""
le la les l de des du d un une est sont que qu qui quel quelle quels quelles quoi peut peuvent
on il ils elle elles dans pour en et ou ne pas au aux se sur par avec sans son sa ses mon ma mes
je j nous vous lorsque quand comment combien pourquoi cette ce cet ces doit faut être avoir selon
entre leur leurs y c s n m t dit délai contrat vente
""".split())

_ENGLISH_WORDS = frozenset("""
the is are was were what which who whom whose when where why how can could does do did should
would will shall may might must of to for with without from by on at this that these those it its
my your their there if an and or not be been being has have had under about after before any
contract sale law
""".split())


def detect_language(text: str) -> str:
    """Return ``"fr"``, ``"en"`` or ``"ar"`` for ``text``."""
    text = text or ""
    arabic = len(_ARABIC_LETTER.findall(text))
    latin = len(_LATIN_LETTER.findall(text))
    if arabic and arabic >= latin:
        return "ar"
    words = _WORD.findall(text.lower())
    if not words:
        return DEFAULT_LANGUAGE
    fr = sum(w in _FRENCH_WORDS for w in words) + sum(bool(re.search(r"[à-öø-ÿ]", w)) for w in words)
    en = sum(w in _ENGLISH_WORDS for w in words)
    return "en" if en > fr else DEFAULT_LANGUAGE


def is_rtl(language: str | None) -> bool:
    return language == "ar"
