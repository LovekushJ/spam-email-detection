"""Heuristic phishing and promotional signal extraction."""

from __future__ import annotations

import re
from typing import Any

SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    "verify",
    "urgent",
    "account",
    "suspended",
    "password",
    "click",
    "winner",
    "free",
    "prize",
    "offer",
    "limited",
    "bank",
    "login",
)

_URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_KEYWORD_PATTERNS: dict[str, re.Pattern[str]] = {
    kw: re.compile(rf"\b{re.escape(kw)}\b", re.IGNORECASE)
    for kw in SUSPICIOUS_KEYWORDS
}


def extract_features(text: str) -> dict[str, Any]:
    """Compute phishing and promotional surface features from raw message text.

    Args:
        text: Raw email or message text.

    Returns:
        Dictionary containing:
            - ``url_count`` (int): Number of URLs detected.
            - ``uppercase_ratio`` (float): Ratio of uppercase letters to alphabetic characters.
            - ``exclamation_count`` (int): Count of ``"!"`` characters.
            - ``dollar_count`` (int): Count of ``"$"`` characters.
            - ``keyword_flags`` (dict[str, bool]): Presence flag for each suspicious keyword.
    """
    if text is None:
        text = ""
    elif not isinstance(text, str):
        text = str(text)

    urls = _URL_PATTERN.findall(text)
    alpha_chars = sum(1 for ch in text if ch.isalpha())
    upper_chars = sum(1 for ch in text if ch.isupper())
    uppercase_ratio = (upper_chars / alpha_chars) if alpha_chars > 0 else 0.0

    keyword_flags = {
        kw: bool(pattern.search(text))
        for kw, pattern in _KEYWORD_PATTERNS.items()
    }

    return {
        "url_count": len(urls),
        "uppercase_ratio": round(uppercase_ratio, 4),
        "exclamation_count": text.count("!"),
        "dollar_count": text.count("$"),
        "keyword_flags": keyword_flags,
    }


def phishing_flags(text: str) -> list[str]:
    """Return human-readable suspicious signal warnings for a message.

    Args:
        text: Raw email or message text.

    Returns:
        List of human-readable warning strings. Empty if no suspicious signals
        were triggered.
    """
    if not text or not isinstance(text, str):
        return []

    feats = extract_features(text)
    kw: dict[str, bool] = feats["keyword_flags"]
    alpha_count = sum(1 for ch in text if ch.isalpha())

    warnings: list[str] = []

    if feats["url_count"] > 0:
        url_count = feats["url_count"]
        suffix = f" ({url_count} URLs)" if url_count > 1 else ""
        warnings.append(f"Contains link{suffix}")

    if alpha_count >= 10 and feats["uppercase_ratio"] >= 0.25:
        warnings.append(
            f"High uppercase ratio ({feats['uppercase_ratio']:.0%} caps)"
        )

    if feats["exclamation_count"] >= 2:
        warnings.append(
            f"Multiple exclamation marks ({feats['exclamation_count']} '!')"
        )

    if feats["dollar_count"] > 0:
        warnings.append(
            f"Contains dollar/currency symbol ({feats['dollar_count']} '$')"
        )

    if kw["urgent"] or kw["limited"]:
        warnings.append("Contains urgent language")

    if any(kw[k] for k in ("verify", "account", "suspended", "password", "login", "bank")):
        matched = [
            k
            for k in ("verify", "account", "suspended", "password", "login", "bank")
            if kw[k]
        ]
        warnings.append(
            "Requests account, banking, or credential verification "
            f"({', '.join(matched)})"
        )

    if kw["click"]:
        warnings.append("Prompts user to click a link")

    if any(kw[k] for k in ("winner", "free", "prize", "offer")):
        matched = [k for k in ("winner", "free", "prize", "offer") if kw[k]]
        warnings.append(
            f"Contains promotional or prize language ({', '.join(matched)})"
        )

    return warnings
