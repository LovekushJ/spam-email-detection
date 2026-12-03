"""Shared text preprocessing utilities for training and inference."""

from __future__ import annotations

import re
import string
from typing import Iterable

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_EMAIL_PATTERN = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE)
_DIGIT_PATTERN = re.compile(r"\d+")
_PUNCT_UNDERSCORE_PATTERN = re.compile(
    rf"[{re.escape(string.punctuation)}]|[^\w\s]|_"
)

_NLTK_RESOURCES: tuple[tuple[str, str], ...] = (
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
)

_nltk_ready: bool = False
_stop_words: set[str] | None = None
_stemmer: PorterStemmer | None = None


def ensure_nltk_data() -> None:
    """Download required NLTK datasets automatically if they are missing."""
    global _nltk_ready, _stop_words, _stemmer
    if _nltk_ready and _stop_words is not None and _stemmer is not None:
        return

    for resource_path, package_name in _NLTK_RESOURCES:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(package_name, quiet=True)

    _stop_words = set(stopwords.words("english"))
    _stemmer = PorterStemmer()
    _nltk_ready = True


def clean_text(text: str) -> str:
    """Clean and normalize raw email/message text for TF-IDF vectorization.

    Steps:
        1. Lowercase the input text.
        2. Replace URLs with the token ``" urltoken "``.
        3. Remove email addresses, numbers, and punctuation.
        4. Tokenize using NLTK ``word_tokenize``.
        5. Remove English stop-words.
        6. Stem remaining tokens with ``PorterStemmer``.
        7. Return the stemmed tokens joined by single spaces.

    Args:
        text: Raw message or email text.

    Returns:
        Cleaned, stemmed whitespace-delimited token string.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)

    ensure_nltk_data()
    assert _stop_words is not None and _stemmer is not None

    normalized = text.lower()
    normalized = _URL_PATTERN.sub(" urltoken ", normalized)
    normalized = _EMAIL_PATTERN.sub(" ", normalized)
    normalized = _DIGIT_PATTERN.sub(" ", normalized)
    normalized = _PUNCT_UNDERSCORE_PATTERN.sub(" ", normalized)

    tokens: Iterable[str] = word_tokenize(normalized)
    cleaned_tokens = [
        _stemmer.stem(token)
        for token in tokens
        if token.strip() and token not in _stop_words
    ]
    return " ".join(cleaned_tokens)
