"""FastAPI service for real-time review scoring and authorised event ingestion."""
from __future__ import annotations

import os
from typing import Any
from fastapi import FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import desc, select

from src.live_ingestion import ingest_review
from src.predict import DEFAULT_MODEL_PATH, load_model, predict_reviews
from src.storage import Feedback, Review, get_session, init_db
from src.drift import monitoring_snapshot

app = FastAPI(
    title="Review Intelligence API",
    version="1.0.0",
    description="Real-time sentiment inference, authorised review ingestion, feedback and monitoring.",
)
_model: Any = None
MODEL_NAME = os.getenv("MODEL_NAME", "amazon-fine-food-linear-svm")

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
    global _model
    init_db()
    if DEFAULT_MODEL_PATH.is_file():
        _model = load_model(DEFAULT_MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _model is not None, "model_name": MODEL_NAME}

def require_model():
    if _model is None:
        raise HTTPException(status_code=503, detail="No trained model artifact is installed.")
    return _model

@app.post("/v1/predict")
def predict(request: PredictionRequest):
    model = require_model()
    try:
        return {"results": predict_reviews(model, [request.review_text]), "model": MODEL_NAME}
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
        result = ingest_review(request.model_dump(), require_model(), MODEL_NAME)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

@app.get("/v1/reviews")
def list_reviews(limit: int = Query(default=100, ge=1, le=500), product_id: str | None = None):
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

@app.post("/v1/reviews/{review_id}/feedback")
def add_feedback(review_id: int, request: FeedbackRequest):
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
def monitoring():
    return monitoring_snapshot()
