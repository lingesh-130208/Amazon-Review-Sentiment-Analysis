"""FastAPI service for real-time review scoring and authorised event ingestion."""
from __future__ import annotations

import os
import joblib
from collections import defaultdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import desc, select

from src.live_ingestion import ingest_review
from src.explain import explain_prediction
from src.topic_modeling import discover_themes
from src.predict import DEFAULT_MODEL_PATH, load_model, predict_reviews
from src.storage import Feedback, Review, get_session, init_db
from src.drift import monitoring_snapshot

app = FastAPI(
    title="Review Intelligence API",
    version="1.1.0",
    description="Real-time sentiment inference, authorised review ingestion, product analytics, feedback and monitoring.",
)
_model: Any = None
_models: dict[str, Any] = {}
_transformer: Any = None
MODEL_NAME = os.getenv("MODEL_NAME", "Linear SVM")
TRANSFORMER_PATH = Path(os.getenv("TRANSFORMER_MODEL_PATH", "artifacts/distilbert-amazon-reviews"))

class PredictionRequest(BaseModel):
    review_text: str = Field(min_length=1, max_length=20_000)

class IngestRequest(BaseModel):
    review_text: str = Field(min_length=1, max_length=20_000)
    source: str = Field(default="webhook", max_length=80)
    external_id: str | None = Field(default=None, max_length=200)
    product_id: str | None = Field(default=None, max_length=200)
    product_name: str | None = Field(default=None, max_length=500)
    created_at: str | None = None

class FeedbackRequest(BaseModel):
    true_sentiment: str
    notes: str | None = Field(default=None, max_length=2000)

@app.on_event("startup")
def startup() -> None:
    global _model, _models, _transformer
    init_db()
    comparison_path = DEFAULT_MODEL_PATH.parent / "model_comparison.joblib"
    if comparison_path.is_file():
        _models = joblib.load(comparison_path)
    if MODEL_NAME in _models:
        _model = _models[MODEL_NAME]
    elif DEFAULT_MODEL_PATH.is_file():
        _model = load_model(DEFAULT_MODEL_PATH)
    if (TRANSFORMER_PATH / "config.json").is_file():
        try:
            from src.deep_predict import load_transformer
            _transformer = load_transformer(str(TRANSFORMER_PATH))
        except Exception:
            _transformer = None

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None,
            "available_classifiers": list(_models.keys()),
            "transformer_loaded": _transformer is not None, "model_name": MODEL_NAME}

@app.get("/v1/models")
def models():
    return {"available": [
        {"name": MODEL_NAME, "type": "scikit-learn", "loaded": _model is not None},
        {"name": "distilbert-amazon-reviews", "type": "transformer", "loaded": _transformer is not None},
    ]}

def require_api_access(token: str | None) -> None:
    if os.getenv("APP_ENV", "development").lower() != "production":
        return
    expected = os.getenv("API_ACCESS_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="Set API_ACCESS_TOKEN before production inference.")
    if token != expected:
        raise HTTPException(status_code=401, detail="Invalid API access token.")

def require_admin(token: str | None) -> None:
    expected = os.getenv("ADMIN_API_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="Set ADMIN_API_TOKEN before enabling administrative endpoints.")
    if token != expected:
        raise HTTPException(status_code=401, detail="Invalid admin token.")

def require_model():
    if _model is None:
        raise HTTPException(status_code=503, detail="No trained Scikit-learn model artifact is installed.")
    return _model

@app.post("/v1/predict")
def predict(request: PredictionRequest, x_api_token: str | None = Header(default=None)):
    require_api_access(x_api_token)
    model = require_model()
    try:
        return {"results": predict_reviews(model, [request.review_text]), "model": MODEL_NAME}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.post("/v1/explain")
def explain(request: PredictionRequest, model_name: str | None = Query(default=None),
            x_api_token: str | None = Header(default=None)):
    require_api_access(x_api_token)
    try:
        return explain_prediction(require_model(model_name), request.review_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.post("/v1/predict/transformer")
def predict_transformer(request: PredictionRequest, x_api_token: str | None = Header(default=None)):
    require_api_access(x_api_token)
    if _transformer is None:
        raise HTTPException(status_code=503, detail="Fine-tuned transformer artifact is not installed.")
    try:
        from src.deep_predict import predict_transformer as run_transformer
        return {"results": run_transformer(_transformer, [request.review_text]),
                "model": "distilbert-amazon-reviews"}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.post("/v1/ingest")
def ingest(request: IngestRequest, x_ingestion_token: str | None = Header(default=None)):
    expected = os.getenv("INGESTION_API_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="Set INGESTION_API_TOKEN before enabling ingestion.")
    if x_ingestion_token != expected:
        raise HTTPException(status_code=401, detail="Invalid ingestion token.")
    try:
        return ingest_review(request.model_dump(), require_model(), MODEL_NAME)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.get("/v1/reviews")
def list_reviews(limit: int = Query(default=100, ge=1, le=500), product_id: str | None = None,
                x_admin_token: str | None = Header(default=None)):
    require_admin(x_admin_token)
    db = get_session()
    try:
        query = select(Review).order_by(desc(Review.created_at)).limit(limit)
        if product_id:
            query = select(Review).where(Review.product_id == product_id).order_by(desc(Review.created_at)).limit(limit)
        rows = db.scalars(query).all()
        return {"items": [{
            "id": r.id, "source": r.source, "product_id": r.product_id,
            "product_name": r.product_name, "review_text": r.review_text,
            "sentiment": r.predicted_sentiment, "model": r.model_name,
            "created_at": r.created_at.isoformat(),
        } for r in rows]}
    finally:
        db.close()

@app.get("/v1/analytics/products")
def product_analytics(limit: int = Query(default=5000, ge=1, le=20000),
                      x_admin_token: str | None = Header(default=None)):
    require_admin(x_admin_token)
    db = get_session()
    try:
        rows = db.scalars(select(Review).order_by(desc(Review.created_at)).limit(limit)).all()
        grouped = defaultdict(lambda: {"reviews": 0, "positive": 0, "negative": 0})
        for row in rows:
            key = row.product_name or row.product_id or "Unspecified product"
            grouped[key]["reviews"] += 1
            grouped[key][row.predicted_sentiment] += 1
        items = []
        for name, counts in grouped.items():
            total = counts["reviews"]
            items.append({"product": name, **counts, "positive_rate": counts["positive"] / total})
        return {"items": sorted(items, key=lambda item: item["reviews"], reverse=True)}
    finally:
        db.close()

@app.get("/v1/analytics/themes")
def review_themes(limit: int = Query(default=1000, ge=20, le=5000),
                  x_admin_token: str | None = Header(default=None)):
    require_admin(x_admin_token)
    db = get_session()
    try:
        rows = db.scalars(select(Review).order_by(desc(Review.created_at)).limit(limit)).all()
        payload = [{"review_text": row.review_text, "sentiment": row.predicted_sentiment} for row in rows]
        try:
            return discover_themes(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        db.close()

@app.post("/v1/reviews/{review_id}/feedback")
def add_feedback(review_id: int, request: FeedbackRequest,
                 x_admin_token: str | None = Header(default=None)):
    require_admin(x_admin_token)
    label = request.true_sentiment.strip().lower()
    if label not in {"positive", "negative"}:
        raise HTTPException(status_code=422, detail="true_sentiment must be positive or negative")
    db = get_session()
    try:
        review = db.get(Review, review_id)
        if review is None:
            raise HTTPException(status_code=404, detail="Review not found")
        row = Feedback(review_id=review_id, true_sentiment=label, notes=request.notes)
        db.add(row)
        db.commit()
        return {"saved": True, "feedback_id": row.id}
    finally:
        db.close()

@app.get("/v1/monitoring")
def monitoring(x_admin_token: str | None = Header(default=None)):
    require_admin(x_admin_token)
    return monitoring_snapshot()
