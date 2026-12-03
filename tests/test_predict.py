"""Smoke tests for trained spam detection models, preprocessing, and heuristics."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import extract_features, phishing_flags  # noqa: E402
from src.preprocess import clean_text  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"

SPAM_SAMPLE = (
    "URGENT! You have WON a FREE $1000 prize! "
    "Click http://win-prize-example.com now to claim your cash reward!"
)
HAM_SAMPLE = (
    "Hi Sarah, can we move tomorrow's team meeting to 2pm? "
    "I'll bring the updated project notes."
)


def test_clean_text_pipeline() -> None:
    """Verify clean_text replaces URLs, removes numbers/punctuation, and stems."""
    cleaned = clean_text("Check https://example.com/offer for 50% OFF today!")
    assert "urltoken" in cleaned
    assert "50" not in cleaned
    assert "https" not in cleaned


def test_phishing_signals() -> None:
    """Verify phishing_flags and extract_features catch suspicious patterns."""
    feats = extract_features(SPAM_SAMPLE)
    assert feats["url_count"] == 1
    assert feats["dollar_count"] == 1
    assert feats["exclamation_count"] >= 2
    assert feats["keyword_flags"]["free"] is True
    assert feats["keyword_flags"]["urgent"] is True

    warnings = phishing_flags(SPAM_SAMPLE)
    assert any("Contains link" in w for w in warnings)
    assert any("urgent" in w.lower() for w in warnings)
    assert phishing_flags(HAM_SAMPLE) == []


def test_models_predict_spam_and_ham() -> None:
    """Load saved vectorizer and models, asserting spam=1 and ham=0 predictions."""
    vectorizer = joblib.load(MODELS_DIR / "vectorizer.joblib")
    nb_model = joblib.load(MODELS_DIR / "nb.joblib")
    svm_model = joblib.load(MODELS_DIR / "svm.joblib")

    spam_vec = vectorizer.transform([clean_text(SPAM_SAMPLE)])
    ham_vec = vectorizer.transform([clean_text(HAM_SAMPLE)])

    assert int(nb_model.predict(spam_vec)[0]) == 1
    assert int(nb_model.predict(ham_vec)[0]) == 0
    assert int(svm_model.predict(spam_vec)[0]) == 1
    assert int(svm_model.predict(ham_vec)[0]) == 0


def test_fastapi_endpoints() -> None:
    """Verify FastAPI /health and /predict handlers plus .eml/.txt parsing."""
    from api import PredictRequest, health, predict_endpoint, root
    from src.inference import parse_email_bytes

    assert root()["status"] == "ok"
    assert health() == {"status": "ok", "models_loaded": True}

    spam_res = predict_endpoint(
        PredictRequest(text=SPAM_SAMPLE, model="Naive Bayes")
    )
    assert spam_res.prediction == 1
    assert spam_res.label == "SPAM"

    ham_res = predict_endpoint(PredictRequest(text=HAM_SAMPLE, model="SVM"))
    assert ham_res.prediction == 0
    assert ham_res.label == "NOT SPAM"

    subject, parsed_text = parse_email_bytes(
        b"Subject: Urgent Offer\n\nClaim your FREE prize now!", "sample.eml"
    )
    assert subject == "Urgent Offer"
    file_res = predict_endpoint(
        PredictRequest(text=parsed_text, model="Naive Bayes")
    )
    assert file_res.prediction == 1


if __name__ == "__main__":
    test_clean_text_pipeline()
    test_phishing_signals()
    test_models_predict_spam_and_ham()
    test_fastapi_endpoints()
    print("All smoke tests passed!")
