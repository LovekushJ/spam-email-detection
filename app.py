"""Streamlit web application for Spam & Phishing Email Detection."""

from __future__ import annotations

import email
import email.policy
import html
import imaplib
import math
import os
import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st

from src.features import extract_features, phishing_flags
from src.preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

EXAMPLE_SPAM = (
    "Subject: CONGRATULATIONS! You are our lucky WINNER!\n\n"
    "Claim your FREE $1,000 gift card prize today! Limited time offer — "
    "reply WIN or visit http://promo-rewards-example.com now!!!"
)

EXAMPLE_PHISHING = (
    "Subject: URGENT: Your Bank Account Has Been Suspended\n\n"
    "Dear Customer, unusual login activity was detected on your account. "
    "Click https://secure-verify-example.com/login immediately to verify your "
    "password and avoid permanent suspension."
)

EXAMPLE_HAM = (
    "Subject: Project sync notes & lunch tomorrow\n\n"
    "Hi Alex,\n"
    "Thanks for sending over the Q3 timeline earlier. Let's meet at 10:30 AM "
    "in Room 4B to review the slides, and grab lunch afterward if you're free.\n"
    "Best,\nJordan"
)


@st.cache_resource
def load_artifacts() -> tuple[Any, Any, Any]:
    """Load and cache the trained TF-IDF vectorizer, Naive Bayes, and SVM models."""
    vectorizer_path = MODELS_DIR / "vectorizer.joblib"
    nb_path = MODELS_DIR / "nb.joblib"
    svm_path = MODELS_DIR / "svm.joblib"

    missing = [p for p in (vectorizer_path, nb_path, svm_path) if not p.exists()]
    if missing:
        missing_names = ", ".join(p.name for p in missing)
        raise FileNotFoundError(
            f"Missing trained model artifacts ({missing_names}) in {MODELS_DIR}. "
            "Run `python src/train.py` first."
        )

    vectorizer = joblib.load(vectorizer_path)
    nb_model = joblib.load(nb_path)
    svm_model = joblib.load(svm_path)
    return vectorizer, nb_model, svm_model


def _sigmoid(x: float) -> float:
    """Compute numerically stable logistic sigmoid for SVM decision scores."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def predict_message(
    text: str,
    model_choice: str,
    vectorizer: Any,
    nb_model: Any,
    svm_model: Any,
) -> tuple[int, float, list[str], dict[str, Any]]:
    """Preprocess text, classify spam/ham, compute confidence, and extract signals."""
    cleaned = clean_text(text)
    features_vec = vectorizer.transform([cleaned])

    if model_choice == "Naive Bayes":
        pred = int(nb_model.predict(features_vec)[0])
        proba = nb_model.predict_proba(features_vec)[0]
        confidence = float(proba[pred])
    else:
        pred = int(svm_model.predict(features_vec)[0])
        margin = float(svm_model.decision_function(features_vec)[0])
        spam_prob = _sigmoid(margin)
        confidence = spam_prob if pred == 1 else (1.0 - spam_prob)

    signals = phishing_flags(text)
    surface_features = extract_features(text)
    return pred, confidence, signals, surface_features


def parse_uploaded_email(raw_bytes: bytes, filename: str) -> tuple[str, str]:
    """Parse an uploaded .eml or .txt file into (subject, full_text)."""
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


def render_prediction_result(
    pred: int,
    confidence: float,
    signals: list[str],
    surface_features: dict[str, Any],
    model_choice: str,
) -> None:
    """Display colored prediction banner, confidence score, and suspicious signals."""
    if pred == 1:
        st.error(
            f"**SPAM** — Predicted by **{model_choice}** "
            f"(Confidence: **{confidence:.1%}**)"
        )
    else:
        st.success(
            f"**NOT SPAM (Ham)** — Predicted by **{model_choice}** "
            f"(Confidence: **{confidence:.1%}**)"
        )

    st.progress(min(max(confidence, 0.0), 1.0))

    st.subheader("Suspicious signals")
    if signals:
        for warning in signals:
            st.warning(f"• {warning}")
    else:
        st.info("No heuristic phishing or promotional signals detected.")

    with st.expander("Surface feature breakdown"):
        kw_hits = [k for k, v in surface_features["keyword_flags"].items() if v]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("URLs", surface_features["url_count"])
        col2.metric("Uppercase Ratio", f"{surface_features['uppercase_ratio']:.1%}")
        col3.metric("'!' Count", surface_features["exclamation_count"])
        col4.metric("'$' Count", surface_features["dollar_count"])
        st.caption(
            "Matched suspicious keywords: "
            + (", ".join(kw_hits) if kw_hits else "None")
        )


def _get_gmail_credentials() -> tuple[str, str]:
    """Read Gmail address and App Password from environment or st.secrets."""
    gmail_user = os.environ.get("GMAIL_ADDRESS", "")
    gmail_pass = os.environ.get("GMAIL_APP_PASSWORD", "")

    if not gmail_user or not gmail_pass:
        try:
            gmail_user = gmail_user or str(st.secrets.get("GMAIL_ADDRESS", ""))
            gmail_pass = gmail_pass or str(st.secrets.get("GMAIL_APP_PASSWORD", ""))
        except Exception:
            pass

    return gmail_user.strip(), gmail_pass.strip()


def fetch_recent_gmail_emails(
    gmail_user: str,
    gmail_app_password: str,
    limit: int,
) -> list[tuple[str, str]]:
    """Fetch the last N emails from Gmail INBOX over IMAP SSL."""
    results: list[tuple[str, str]] = []
    with imaplib.IMAP4_SSL("imap.gmail.com") as mail:
        mail.login(gmail_user, gmail_app_password)
        mail.select("INBOX", readonly=True)
        status, data = mail.search(None, "ALL")
        if status != "OK" or not data or not data[0]:
            return results

        email_ids = data[0].split()[-limit:]
        for eid in reversed(email_ids):
            fetch_status, msg_data = mail.fetch(eid, "(RFC822)")
            if fetch_status != "OK" or not msg_data:
                continue
            raw_email = None
            for part in msg_data:
                if isinstance(part, tuple) and len(part) >= 2:
                    raw_email = part[1]
                    break
            if raw_email is None:
                continue
            subject, full_text = parse_uploaded_email(raw_email, "message.eml")
            results.append((subject, full_text))
    return results


def _set_example_text(example_text: str) -> None:
    """Callback to populate the email input text area."""
    st.session_state["email_input"] = example_text


def main() -> None:
    """Run the Streamlit Spam Email Detection interface."""
    st.set_page_config(
        page_title="Spam & Phishing Email Detector",
        page_icon="🛡️",
        layout="centered",
    )

    st.title("🛡️ Spam & Phishing Email Detector")
    st.write(
        "Classify emails and messages as **SPAM** or **NOT SPAM** using "
        "TF-IDF + Machine Learning, alongside heuristic phishing and "
        "promotional signal detection."
    )

    try:
        vectorizer, nb_model, svm_model = load_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    with st.sidebar:
        st.header("Model Settings")
        model_choice = st.radio(
            "Choose classifier",
            options=["Naive Bayes", "SVM"],
            index=0,
            help=(
                "Multinomial Naive Bayes achieved the highest spam precision "
                "(99.25%, fewest false positives) and outputs calibrated probabilities. "
                "Linear SVM achieved slightly higher spam recall (89.93%) and F1 (93.71%)."
            ),
        )
        st.markdown("---")
        st.caption(
            "Preprocessing uses the shared `clean_text()` pipeline "
            "(URL tokenizing, stop-word removal, Porter stemming, and TF-IDF 1-2 n-grams)."
        )

    tab_paste, tab_upload, tab_gmail = st.tabs(
        ["Paste or Upload Email", "Upload .eml / .txt", "Check my Gmail (local only)"]
    )

    with tab_paste:
        if "email_input" not in st.session_state:
            st.session_state["email_input"] = ""

        st.caption("Try an example:")
        ex_col1, ex_col2, ex_col3 = st.columns(3)
        ex_col1.button(
            "Spam Example",
            use_container_width=True,
            on_click=_set_example_text,
            args=(EXAMPLE_SPAM,),
        )
        ex_col2.button(
            "Phishing Example",
            use_container_width=True,
            on_click=_set_example_text,
            args=(EXAMPLE_PHISHING,),
        )
        ex_col3.button(
            "Normal Email",
            use_container_width=True,
            on_click=_set_example_text,
            args=(EXAMPLE_HAM,),
        )

        email_text = st.text_area(
            "Email Subject and Body",
            key="email_input",
            height=200,
            placeholder="Paste email subject and body here...",
        )

        if st.button("Check", type="primary", use_container_width=True):
            if not email_text.strip():
                st.warning("Please enter or load an email message before checking.")
            else:
                pred, confidence, signals, surface_features = predict_message(
                    email_text, model_choice, vectorizer, nb_model, svm_model
                )
                render_prediction_result(
                    pred, confidence, signals, surface_features, model_choice
                )

    with tab_upload:
        uploaded_file = st.file_uploader(
            "Upload an email file (.eml or .txt)",
            type=["eml", "txt"],
        )
        if uploaded_file is not None:
            raw_bytes = uploaded_file.read()
            subject, parsed_text = parse_uploaded_email(
                raw_bytes, uploaded_file.name
            )
            st.text_input("Extracted Subject", value=subject, disabled=True)
            with st.expander("Preview parsed email content"):
                st.text(parsed_text[:3000])

            pred, confidence, signals, surface_features = predict_message(
                parsed_text, model_choice, vectorizer, nb_model, svm_model
            )
            render_prediction_result(
                pred, confidence, signals, surface_features, model_choice
            )

    with tab_gmail:
        st.warning(
            "**Local use only:** This feature connects directly to "
            "`imap.gmail.com` using an App Password from environment variables "
            "(`GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD`) or `st.secrets`. "
            "**Do NOT deploy this app publicly with personal Gmail credentials configured.**"
        )
        env_user, env_pass = _get_gmail_credentials()
        if env_user:
            st.info(f"Configured Gmail account: `{env_user}`")
        else:
            st.info(
                "Set `GMAIL_ADDRESS` and `GMAIL_APP_PASSWORD` in your local "
                "environment or `.streamlit/secrets.toml` to enable Gmail checking."
            )

        num_emails = st.slider(
            "Number of recent inbox emails to check", min_value=1, max_value=25, value=5
        )
        if st.button("Fetch & Classify Recent Emails"):
            if not env_user or not env_pass:
                st.error(
                    "Missing `GMAIL_ADDRESS` or `GMAIL_APP_PASSWORD`. "
                    "Configure both in environment variables or `.streamlit/secrets.toml`."
                )
            else:
                try:
                    with st.spinner("Connecting to imap.gmail.com..."):
                        fetched = fetch_recent_gmail_emails(
                            env_user, env_pass, num_emails
                        )
                    if not fetched:
                        st.info("No messages found in INBOX.")
                    else:
                        rows = []
                        for subject, full_text in fetched:
                            pred, confidence, _, _ = predict_message(
                                full_text, model_choice, vectorizer, nb_model, svm_model
                            )
                            rows.append(
                                {
                                    "Subject": subject,
                                    "Prediction": "SPAM" if pred == 1 else "NOT SPAM",
                                    "Confidence": f"{confidence:.1%}",
                                }
                            )
                        st.dataframe(
                            pd.DataFrame(rows),
                            use_container_width=True,
                            hide_index=True,
                        )
                except imaplib.IMAP4.error as exc:
                    st.error(f"IMAP authentication/connection failed: {exc}")
                except OSError as exc:
                    st.error(f"Network error connecting to Gmail IMAP: {exc}")


if __name__ == "__main__":
    main()
