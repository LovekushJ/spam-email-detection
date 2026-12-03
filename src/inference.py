"""Shared model loading, email parsing, and prediction helpers."""

from __future__ import annotations

import email
import email.policy
import html
import math
import re
from pathlib import Path
from typing import Any

import joblib

from src.features import extract_features, phishing_flags
from src.preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = BASE_DIR / "models"


def load_model_artifacts(
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> tuple[Any, Any, Any]:
    """Load the trained TF-IDF vectorizer, Naive Bayes, and SVM models."""
    vectorizer_path = models_dir / "vectorizer.joblib"
    nb_path = models_dir / "nb.joblib"
    svm_path = models_dir / "svm.joblib"

    missing = [p for p in (vectorizer_path, nb_path, svm_path) if not p.exists()]
    if missing:
        missing_names = ", ".join(p.name for p in missing)
        raise FileNotFoundError(
            f"Missing trained model artifacts ({missing_names}) in {models_dir}. "
            "Run `python src/train.py` first."
        )

    return (
        joblib.load(vectorizer_path),
        joblib.load(nb_path),
        joblib.load(svm_path),
    )


def sigmoid(x: float) -> float:
    """Compute numerically stable logistic sigmoid for SVM decision scores."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def predict_spam(
    text: str,
    model_choice: str,
    vectorizer: Any,
    nb_model: Any,
    svm_model: Any,
) -> tuple[int, float, list[str], dict[str, Any]]:
    """Preprocess text, classify spam/ham, compute confidence, and extract signals."""
    cleaned = clean_text(text)
    features_vec = vectorizer.transform([cleaned])

    normalized_choice = model_choice.strip().lower()
    if normalized_choice in ("naive bayes", "nb", "multinomial naive bayes"):
        pred = int(nb_model.predict(features_vec)[0])
        proba = nb_model.predict_proba(features_vec)[0]
        confidence = float(proba[pred])
    elif normalized_choice in ("svm", "linear svm", "linearsvc"):
        pred = int(svm_model.predict(features_vec)[0])
        margin = float(svm_model.decision_function(features_vec)[0])
        spam_prob = sigmoid(margin)
        confidence = spam_prob if pred == 1 else (1.0 - spam_prob)
    else:
        raise ValueError(
            f"Unsupported model '{model_choice}'. Choose 'Naive Bayes' or 'SVM'."
        )

    signals = phishing_flags(text)
    surface_features = extract_features(text)
    return pred, confidence, signals, surface_features


def parse_email_bytes(raw_bytes: bytes, filename: str) -> tuple[str, str]:
    """Parse an uploaded ``.eml`` or ``.txt`` file into ``(subject, full_text)``."""
    if filename.lower().endswith(".eml"):
        msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(
            raw_bytes
        )
        subject = str(msg.get("Subject", "") or "")
        body_part = msg.get_body(preferencelist=("plain", "html"))
        body_text = ""
        if body_part is not None:
            content = body_part.get_content()
            if body_part.get_content_type() == "text/html":
                content = re.sub(r"<[^>]+>", " ", str(content))
                content = html.unescape(content)
            body_text = str(content)
        elif not msg.is_multipart():
            payload = msg.get_payload(decode=True)
            if isinstance(payload, bytes):
                body_text = payload.decode("utf-8", errors="replace")
            else:
                body_text = str(msg.get_payload() or "")

        combined = f"Subject: {subject}\n\n{body_text}".strip()
        return subject or "(No Subject)", combined

    text = raw_bytes.decode("utf-8", errors="replace")
    return filename, text
