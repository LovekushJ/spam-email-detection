"""FastAPI backend for Render deployment of Spam & Phishing Email Detection."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.inference import load_model_artifacts, parse_email_bytes, predict_spam
from src.preprocess import ensure_nltk_data

_artifacts: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load ML artifacts and NLTK resources once at server startup."""
    ensure_nltk_data()
    vectorizer, nb_model, svm_model = load_model_artifacts()
    _artifacts["vectorizer"] = vectorizer
    _artifacts["nb_model"] = nb_model
    _artifacts["svm_model"] = svm_model
    yield
    _artifacts.clear()


app = FastAPI(
    title="Spam & Phishing Email Detection API",
    description="Classify emails/messages as SPAM or NOT SPAM with suspicious signal warnings.",
    version="1.0.0",
    lifespan=lifespan,
)

raw_origins = os.environ.get("ALLOWED_ORIGINS", "*").strip()
allow_origins = (
    ["*"]
    if raw_origins == "*"
    else [o.strip() for o in raw_origins.split(",") if o.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    """Request body for text classification."""

    text: str = Field(..., min_length=1, description="Email subject and body text.")
    model: Literal["Naive Bayes", "SVM"] = Field(
        default="Naive Bayes",
        description="Classifier to run.",
    )


class PredictResponse(BaseModel):
    """Prediction response payload."""

    prediction: int
    label: str
    confidence: float
    model: str
    suspicious_signals: list[str]
    surface_features: dict[str, Any]


def _get_artifacts() -> tuple[Any, Any, Any]:
    if not _artifacts:
        ensure_nltk_data()
        vectorizer, nb_model, svm_model = load_model_artifacts()
        _artifacts["vectorizer"] = vectorizer
        _artifacts["nb_model"] = nb_model
        _artifacts["svm_model"] = svm_model
    return (
        _artifacts["vectorizer"],
        _artifacts["nb_model"],
        _artifacts["svm_model"],
    )


@app.get("/")
def root() -> dict[str, str]:
    """Service metadata endpoint."""
    return {
        "status": "ok",
        "service": "spam-email-detection-api",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    """Health check endpoint for Render."""
    vectorizer, nb_model, svm_model = _get_artifacts()
    loaded = all(x is not None for x in (vectorizer, nb_model, svm_model))
    return {"status": "ok", "models_loaded": loaded}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(payload: PredictRequest) -> PredictResponse:
    """Classify pasted email/message text."""
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be blank.")

    vectorizer, nb_model, svm_model = _get_artifacts()
    pred, confidence, signals, surface_features = predict_spam(
        payload.text, payload.model, vectorizer, nb_model, svm_model
    )
    return PredictResponse(
        prediction=pred,
        label="SPAM" if pred == 1 else "NOT SPAM",
        confidence=round(confidence, 4),
        model=payload.model,
        suspicious_signals=signals,
        surface_features=surface_features,
    )


@app.post("/predict-file")
async def predict_file_endpoint(
    file: UploadFile = File(...),
    model: Literal["Naive Bayes", "SVM"] = Form("Naive Bayes"),
) -> dict[str, Any]:
    """Parse an uploaded .eml or .txt file and classify its content."""
    filename = file.filename or "message.txt"
    if not filename.lower().endswith((".eml", ".txt")):
        raise HTTPException(
            status_code=400,
            detail="Only .eml and .txt files are supported.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    subject, parsed_text = parse_email_bytes(raw_bytes, filename)
    if not parsed_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Could not extract text content from the uploaded file.",
        )

    vectorizer, nb_model, svm_model = _get_artifacts()
    pred, confidence, signals, surface_features = predict_spam(
        parsed_text, model, vectorizer, nb_model, svm_model
    )
    return {
        "filename": filename,
        "subject": subject,
        "preview": parsed_text[:2000],
        "prediction": pred,
        "label": "SPAM" if pred == 1 else "NOT SPAM",
        "confidence": round(confidence, 4),
        "model": model,
        "suspicious_signals": signals,
        "surface_features": surface_features,
    }
