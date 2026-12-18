"""Operational monitoring for prediction mix, recent distribution shift and human feedback."""
from __future__ import annotations
import math
from sqlalchemy import desc, func, select
from src.storage import Feedback, Review, get_session

def _js_divergence(left: list[str], right: list[str]) -> float:
    # Smoothed binary Jensen-Shannon divergence in bits.
    eps = 1e-6
    def distribution(values):
        n = len(values)
        positive = (sum(value == "positive" for value in values) + eps) / (n + 2 * eps)
        negative = 1.0 - positive
        return [positive, negative]
    p, q = distribution(left), distribution(right)
    middle = [(a + b) / 2 for a, b in zip(p, q)]
    def kl(a, b):
        return sum(x * math.log2(x / y) for x, y in zip(a, b))
    return 0.5 * kl(p, middle) + 0.5 * kl(q, middle)

def monitoring_snapshot(window_size: int = 200) -> dict:
    db = get_session()
    try:
        total = db.scalar(select(func.count(Review.id))) or 0
        positive = db.scalar(select(func.count(Review.id)).where(Review.predicted_sentiment == "positive")) or 0
        negative = total - positive
        feedback_rows = db.execute(
            select(Review.id, Review.predicted_sentiment, Feedback.true_sentiment)
            .join(Feedback, Feedback.review_id == Review.id)
            .order_by(desc(Feedback.created_at))
        ).all()
        latest_feedback = {}
        for review_id, predicted, truth in feedback_rows:
            latest_feedback.setdefault(review_id, (predicted, truth))
        labelled = len(latest_feedback)
        correct = sum(pred == truth for pred, truth in latest_feedback.values())
        accuracy = correct / labelled if labelled else None
        recent_rows = db.scalars(
            select(Review.predicted_sentiment).order_by(desc(Review.created_at)).limit(window_size * 2)
        ).all()
        recent = list(recent_rows[:window_size])
        previous = list(recent_rows[window_size:window_size * 2])
        shift = None
        if len(recent) >= 30 and len(previous) >= 30:
            shift = _js_divergence(recent, previous)
        alerts = []
        if accuracy is not None and accuracy < 0.80:
            alerts.append("Human-verified accuracy is below 80%; review recent errors and consider retraining.")
        if shift is not None and shift >= 0.10:
            alerts.append("Recent prediction mix differs from the preceding window (Jensen-Shannon >= 0.10); inspect incoming data.")
        return {
            "total_reviews": int(total),
            "predicted_positive": int(positive),
            "predicted_negative": int(negative),
            "positive_rate": positive / total if total else None,
            "human_feedback_count": labelled,
            "feedback_accuracy": accuracy,
            "prediction_distribution_shift": {
                "metric": "Jensen-Shannon divergence on binary prediction mix",
                "value": shift,
                "recent_window": len(recent),
                "reference_window": len(previous),
                "threshold": 0.10,
            },
            "alerts": alerts,
            "monitoring_note": "This is a prediction-distribution alert, not proof of semantic drift. Confirm with labelled samples and input-text analysis before retraining.",
        }
    finally:
        db.close()
