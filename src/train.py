"""Training, hyperparameter tuning, evaluation, and artifact export pipeline."""

from __future__ import annotations

import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import clean_text, ensure_nltk_data  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

PRIMARY_DATA_PATH = DATA_DIR / "spam.csv"
EXTRA_DATA_PATH = DATA_DIR / "extra.csv"
UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
)


def download_uci_dataset(destination: Path = PRIMARY_DATA_PATH) -> Path:
    """Download the UCI SMS Spam Collection and save it as a CSV file.

    Args:
        destination: Target CSV path with ``label`` and ``text`` columns.

    Returns:
        Path to the saved CSV file.

    Raises:
        RuntimeError: If downloading or extracting the dataset fails.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        request = urllib.request.Request(
            UCI_DATASET_URL,
            headers={"User-Agent": "Mozilla/5.0 (SpamDetector/1.0)"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            archive_bytes = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            "Failed to download UCI SMS Spam Collection from "
            f"{UCI_DATASET_URL}.\n"
            "Manual fallback:\n"
            "  1. Download a spam dataset CSV (e.g., Kaggle SMS Spam Collection).\n"
            f"  2. Save it with columns 'label' (spam/ham) and 'text' at:\n"
            f"     {destination}\n"
            f"Original error: {exc}"
        ) from exc

    try:
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
            if "SMSSpamCollection" not in zf.namelist():
                raise RuntimeError(
                    "Expected 'SMSSpamCollection' inside the downloaded zip archive."
                )
            with zf.open("SMSSpamCollection") as raw_file:
                df = pd.read_csv(
                    raw_file,
                    sep="\t",
                    header=None,
                    names=["label", "text"],
                    encoding="utf-8",
                )
    except (zipfile.BadZipFile, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise RuntimeError(
            f"Downloaded archive could not be parsed: {exc}"
        ) from exc

    df.to_csv(destination, index=False, encoding="utf-8")
    return destination


def _encode_labels(series: pd.Series) -> pd.Series:
    """Encode string/numeric labels into binary integers (spam=1, ham=0)."""
    mapping = {"ham": 0, "spam": 1, "0": 0, "1": 1}
    normalized = series.astype(str).str.strip().str.lower()
    encoded = normalized.map(mapping)
    if encoded.isna().any():
        unknown = sorted(normalized[encoded.isna()].unique().tolist())
        raise ValueError(f"Unsupported label values found in dataset: {unknown}")
    return encoded.astype(int)


def load_datasets(
    primary_path: Path = PRIMARY_DATA_PATH,
    extra_path: Path = EXTRA_DATA_PATH,
) -> pd.DataFrame:
    """Load the primary dataset and concatenate ``data/extra.csv`` if present.

    Args:
        primary_path: Path to ``data/spam.csv``.
        extra_path: Optional path to ``data/extra.csv``.

    Returns:
        Combined DataFrame with ``label``, ``text``, and integer ``target`` columns.
    """
    if not primary_path.exists():
        print(f"[INFO] {primary_path} not found. Downloading UCI dataset...")
        download_uci_dataset(primary_path)
        print(f"[INFO] Saved dataset to {primary_path}")

    df = pd.read_csv(primary_path, encoding="utf-8")
    if not {"label", "text"}.issubset(df.columns):
        raise ValueError(
            f"{primary_path} must contain 'label' and 'text' columns. "
            f"Found: {list(df.columns)}"
        )
    df = df[["label", "text"]].copy()

    if extra_path.exists():
        print(f"[INFO] Found optional dataset {extra_path}. Concatenating...")
        extra_df = pd.read_csv(extra_path, encoding="utf-8")
        if not {"label", "text"}.issubset(extra_df.columns):
            raise ValueError(
                f"{extra_path} must contain 'label' and 'text' columns. "
                f"Found: {list(extra_df.columns)}"
            )
        df = pd.concat([df, extra_df[["label", "text"]]], ignore_index=True)

    df = df.dropna(subset=["label", "text"]).reset_index(drop=True)
    df["text"] = df["text"].astype(str)
    df["target"] = _encode_labels(df["label"])
    df["label"] = df["target"].map({0: "ham", 1: "spam"})
    return df


def save_confusion_matrix_plot(
    cm: np.ndarray,
    model_name: str,
    output_path: Path,
) -> None:
    """Plot and save a confusion matrix heatmap for a trained classifier."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Ham (0)", "Spam (1)"],
        yticklabels=["Ham (0)", "Spam (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_combined_confusion_matrices(
    cms: list[tuple[str, np.ndarray]],
    output_path: Path,
) -> None:
    """Save a side-by-side confusion matrix comparison figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(cms), figsize=(10.5, 4.3))
    if len(cms) == 1:
        axes = [axes]

    for ax, (name, cm) in zip(axes, cms):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Ham (0)", "Spam (1)"],
            yticklabels=["Ham (0)", "Spam (1)"],
            ax=ax,
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(name)

    fig.suptitle("Confusion Matrices Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_model(
    name: str,
    model: Any,
    X_test_vec: Any,
    y_test: np.ndarray,
    best_params: dict[str, Any],
    cv_best_f1: float,
) -> tuple[dict[str, Any], np.ndarray, str]:
    """Compute test-set metrics, confusion matrix, and classification report."""
    y_pred = model.predict(X_test_vec)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Ham (0)", "Spam (1)"],
        digits=4,
    )
    metrics = {
        "model": name,
        "best_params": str(best_params),
        "cv_best_f1": round(float(cv_best_f1), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "spam_precision": round(
            float(precision_score(y_test, y_pred, pos_label=1)), 4
        ),
        "spam_recall": round(
            float(recall_score(y_test, y_pred, pos_label=1)), 4
        ),
        "spam_f1": round(float(f1_score(y_test, y_pred, pos_label=1)), 4),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }
    return metrics, cm, report


def select_best_model(comparison_df: pd.DataFrame) -> tuple[str, str]:
    """Select the best model prioritizing spam precision, then spam F1."""
    ranked = comparison_df.sort_values(
        by=["spam_precision", "spam_f1", "accuracy"],
        ascending=False,
    ).reset_index(drop=True)
    best = ranked.iloc[0]
    runner_up = ranked.iloc[1]
    reason = (
        f"{best['model']} is selected as the best model because we prioritize "
        f"spam precision (minimizing false positives where legitimate ham emails "
        f"are wrongly flagged as spam). It achieved {best['spam_precision']:.4f} "
        f"spam precision (FP={int(best['fp'])}) and {best['spam_f1']:.4f} F1 "
        f"(vs. {runner_up['model']} with {runner_up['spam_precision']:.4f} "
        f"spam precision, FP={int(runner_up['fp'])}, and {runner_up['spam_f1']:.4f} F1)."
    )
    return str(best["model"]), reason


def run_training() -> pd.DataFrame:
    """Execute the full data loading, preprocessing, tuning, evaluation, and saving."""
    ensure_nltk_data()
    df = load_datasets()
    print(
        f"[INFO] Loaded {len(df)} messages "
        f"(ham={(df['target'] == 0).sum()}, spam={(df['target'] == 1).sum()})."
    )

    print("[INFO] Preprocessing text with clean_text()...")
    df["clean_text"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"].to_numpy(dtype=object),
        df["target"].to_numpy(dtype=int),
        test_size=0.2,
        stratify=df["target"].to_numpy(dtype=int),
        random_state=42,
    )
    print(
        f"[INFO] Stratified 80/20 split -> train={len(X_train)}, test={len(X_test)}"
    )

    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    print(
        f"[INFO] TF-IDF vocabulary size: {len(vectorizer.vocabulary_)}"
    )

    # 1. Multinomial Naive Bayes
    print("[INFO] Tuning MultinomialNB with GridSearchCV (cv=5, scoring='f1')...")
    nb_grid = GridSearchCV(
        estimator=MultinomialNB(),
        param_grid={"alpha": [0.1, 0.5, 1.0]},
        scoring="f1",
        cv=5,
        n_jobs=-1,
    )
    nb_grid.fit(X_train_vec, y_train)
    nb_best = nb_grid.best_estimator_

    # 2. Linear SVM
    print("[INFO] Tuning LinearSVC with GridSearchCV (cv=5, scoring='f1')...")
    svm_grid = GridSearchCV(
        estimator=LinearSVC(random_state=42),
        param_grid={"C": [0.1, 1, 10]},
        scoring="f1",
        cv=5,
        n_jobs=-1,
    )
    svm_grid.fit(X_train_vec, y_train)
    svm_best = svm_grid.best_estimator_

    # Evaluate both
    nb_metrics, nb_cm, nb_report = evaluate_model(
        "Multinomial Naive Bayes",
        nb_best,
        X_test_vec,
        y_test,
        nb_grid.best_params_,
        nb_grid.best_score_,
    )
    svm_metrics, svm_cm, svm_report = evaluate_model(
        "Linear SVM",
        svm_best,
        X_test_vec,
        y_test,
        svm_grid.best_params_,
        svm_grid.best_score_,
    )

    comparison_df = pd.DataFrame([nb_metrics, svm_metrics])

    # Save reports
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison_path = REPORTS_DIR / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    save_confusion_matrix_plot(
        nb_cm,
        "Multinomial Naive Bayes",
        REPORTS_DIR / "confusion_matrix_nb.png",
    )
    save_confusion_matrix_plot(
        svm_cm,
        "Linear SVM",
        REPORTS_DIR / "confusion_matrix_svm.png",
    )
    save_combined_confusion_matrices(
        [("Multinomial Naive Bayes", nb_cm), ("Linear SVM", svm_cm)],
        REPORTS_DIR / "confusion_matrices.png",
    )

    # Save models & vectorizer
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, MODELS_DIR / "vectorizer.joblib")
    joblib.dump(nb_best, MODELS_DIR / "nb.joblib")
    joblib.dump(svm_best, MODELS_DIR / "svm.joblib")

    print("\n=== Multinomial Naive Bayes ===")
    print(f"Best Params: {nb_grid.best_params_} | CV Best F1: {nb_grid.best_score_:.4f}")
    print("Confusion Matrix:\n", nb_cm)
    print(nb_report)

    print("=== Linear SVM ===")
    print(f"Best Params: {svm_grid.best_params_} | CV Best F1: {svm_grid.best_score_:.4f}")
    print("Confusion Matrix:\n", svm_cm)
    print(svm_report)

    print("=== Model Comparison ===")
    print(comparison_df.to_string(index=False))

    _, reason = select_best_model(comparison_df)
    print(f"\n[BEST MODEL] {reason}")
    print(f"[INFO] Saved artifacts to {MODELS_DIR} and reports to {REPORTS_DIR}")
    return comparison_df


if __name__ == "__main__":
    run_training()
