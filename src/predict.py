"""Load the trained pipeline and classify unseen review text."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

DEFAULT_MODEL_PATH = Path("artifacts/sentiment_model.joblib")


def load_model(path: str | Path = DEFAULT_MODEL_PATH) -> Any:
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run "
            "'python -m src.train --data data/raw/Reviews.csv' first."
        )
    return joblib.load(model_path)


def predict_reviews(model: Any, reviews: list[str]) -> list[dict[str, object]]:
    """Return sentiment and raw SVM margin (never mislabel it as probability)."""
    cleaned = [str(review).strip() for review in reviews]
    if not cleaned or any(not review for review in cleaned):
        raise ValueError("Supply one or more non-empty review texts.")
    labels = model.predict(cleaned)
    margins = model.decision_function(cleaned) if hasattr(model, "decision_function") else None
    results = []
    for index, label in enumerate(labels):
        row: dict[str, object] = {
            "sentiment": "positive" if int(label) == 1 else "negative",
            "label": int(label),
        }
        if margins is not None:
            row["decision_score"] = float(margins[index])
        results.append(row)
    return results
