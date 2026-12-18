"""Validate, deduplicate, score and persist incoming review events."""
from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from src.storage import Review, get_session
from src.predict import predict_reviews

MAX_REVIEW_CHARS = 20_000

def ingest_review(payload: dict[str, Any], model: Any, model_name: str = "sentiment_model") -> dict[str, Any]:
    text = str(payload.get("review_text", payload.get("text", ""))).strip()
    if not text:
        raise ValueError("review_text is required and cannot be empty")
    if len(text) > MAX_REVIEW_CHARS:
        raise ValueError(f"Review text exceeds {MAX_REVIEW_CHARS} characters")
    source = str(payload.get("source", "webhook")).strip()[:80] or "webhook"
    external_id = str(payload["external_id"])[:200] if payload.get("external_id") else None
    digest = hashlib.sha256((source + "\0" + (external_id or text)).encode("utf-8")).hexdigest()
    db = get_session()
    try:
        existing = db.scalar(select(Review).where(Review.text_hash == digest))
        if existing:
            return {"id": existing.id, "duplicate": True, "sentiment": existing.predicted_sentiment,
                    "model": existing.model_name}
        prediction = predict_reviews(model, [text])[0]
        created = None
        if payload.get("created_at"):
            created = datetime.fromisoformat(str(payload["created_at"]).replace("Z", "+00:00"))
        row = Review(
            source=source, external_id=external_id,
            product_id=str(payload["product_id"])[:200] if payload.get("product_id") else None,
            product_name=str(payload["product_name"])[:500] if payload.get("product_name") else None,
            review_text=text, text_hash=digest,
            predicted_sentiment=str(prediction["sentiment"]), model_name=model_name,
            decision_score=float(prediction["decision_score"]) if "decision_score" in prediction else None,
            source_created_at=created,
        )
        db.add(row)
        try:
            db.commit()
        except IntegrityError:
            # Concurrent duplicate webhook deliveries can race between the first lookup and insert.
            db.rollback()
            existing = db.scalar(select(Review).where(Review.text_hash == digest))
            if existing:
                return {"id": existing.id, "duplicate": True, "sentiment": existing.predicted_sentiment,
                        "model": existing.model_name}
            raise
        db.refresh(row)
        return {"id": row.id, "duplicate": False, "sentiment": row.predicted_sentiment,
                "decision_score": row.decision_score, "model": row.model_name}
    finally:
        db.close()
