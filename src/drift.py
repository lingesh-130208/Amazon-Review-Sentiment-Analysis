"""Lightweight operational monitoring based on real prediction and human-feedback records."""
from __future__ import annotations
from sqlalchemy import func, select
from src.storage import Feedback, Review, get_session

def monitoring_snapshot() -> dict:
    db = get_session()
    try:
        total = db.scalar(select(func.count(Review.id))) or 0
        positive = db.scalar(select(func.count(Review.id)).where(Review.predicted_sentiment == "positive")) or 0
        negative = total - positive
        feedback_rows = db.execute(
            select(Review.predicted_sentiment, Feedback.true_sentiment)
            .join(Feedback, Feedback.review_id == Review.id)
        ).all()
        labelled = len(feedback_rows)
        correct = sum(pred == truth for pred, truth in feedback_rows)
        accuracy = correct / labelled if labelled else None
        return {
            "total_reviews": int(total),
            "predicted_positive": int(positive),
            "predicted_negative": int(negative),
            "positive_rate": positive / total if total else None,
            "human_feedback_count": labelled,
            "feedback_accuracy": accuracy,
            "alerts": (
                ["Human-verified accuracy is below 80%; review recent errors and consider retraining."]
                if accuracy is not None and accuracy < 0.80 else []
            ),
            "monitoring_note": "Prediction mix is a volume signal, not proof of statistical drift. Drift confirmation requires labelled, time-windowed data.",
        }
    finally:
        db.close()
