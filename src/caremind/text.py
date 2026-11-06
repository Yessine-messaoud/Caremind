"""Small text utilities shared across ingestion, retrieval and generation."""

import math
import re
import unicodedata
from typing import Literal

Language = Literal["fr", "en"]

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)

_FR_MARKERS = frozenset(
    [
        "le",
        "la",
        "les",
        "un",
        "une",
        "des",
        "du",
        "de",
        "et",
        "est",
        "sont",
        "pour",
        "avec",
        "sans",
        "dans",
        "sur",
        "que",
        "qui",
        "quoi",
        "comment",
        "mon",
        "ma",
        "mes",
        "ton",
        "ta",
        "tes",
        "son",
        "sa",
        "ses",
        "votre",
        "vos",
        "notre",
        "nos",
        "je",
        "tu",
        "il",
        "elle",
        "nous",
        "vous",
        "ils",
        "elles",
        "ce",
        "cette",
        "ces",
        "au",
        "aux",
        "pas",
        "ne",
        "peut",
        "faire",
        "puis",
        "dois",
        "quelle",
        "quel",
        "quelles",
        "quels",
        "où",
    ]
)
_EN_MARKERS = frozenset(
    [
        "the",
        "a",
        "an",
        "and",
        "is",
        "are",
        "for",
        "with",
        "without",
        "in",
        "on",
        "that",
        "which",
        "what",
        "how",
        "my",
        "your",
        "our",
        "his",
        "her",
        "their",
        "i",
        "you",
        "he",
        "she",
        "we",
        "they",
        "this",
        "these",
        "those",
        "to",
        "of",
        "not",
        "can",
        "do",
        "does",
        "should",
        "it",
    ]
)


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def normalize(text: str) -> str:
    """Lowercase, accent-free text used for keyword matching."""
    return strip_accents(text).lower()


def detect_language(text: str, default: Language = "fr") -> Language:
    """Cheap FR/EN detection based on function words and French diacritics."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    fr = sum(w in _FR_MARKERS for w in words)
    en = sum(w in _EN_MARKERS for w in words)
    if re.search(r"[éèêàùçôîœ]", text.lower()):
        fr += 1
    if fr == en:
        return default
    return "fr" if fr > en else "en"


def estimate_tokens(text: str) -> int:
    """Approximate subword token count (~1.3 tokens per word for FR/EN + punctuation).

    Avoids loading a tokenizer; precise enough for chunk sizing.
    """
    words = len(_WORD_RE.findall(text))
    punct = len(_PUNCT_RE.findall(text))
    return math.ceil(words * 1.3) + punct
