"""Retrain the baseline using the original corpus plus human-verified corrections."""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sqlalchemy import desc, select

from src.data import load_reviews
from src.modeling import train_and_evaluate
from src.preprocessing import prepare_reviews
from src.storage import Feedback, ModelRun, Review, get_session, init_db

def run(data_path: str, output_dir: str = "artifacts") -> dict:
    init_db()
    base, audit = prepare_reviews(load_reviews(data_path))
    db = get_session()
    try:
        corrections = db.execute(
            select(Review.review_text, Feedback.true_sentiment, Feedback.created_at)
            .join(Feedback, Feedback.review_id == Review.id)
            .order_by(desc(Feedback.created_at))
        ).all()
    finally:
        db.close()
    latest: dict[str, int] = {}
    for text, sentiment, _created in corrections:
        if text not in latest:
            latest[text] = 1 if sentiment == "positive" else 0
    corrected = pd.DataFrame(
        [{"review_text": text, "sentiment": label} for text, label in latest.items()]
    )
    if not corrected.empty:
        # Human labels supersede the weak rating-derived label for the same text.
        base = base.loc[~base.review_text.isin(corrected.review_text)]
        combined = pd.concat([base, corrected], ignore_index=True)
    else:
        combined = base
    if len(combined) < 60 or combined.sentiment.nunique() != 2:
        raise ValueError("Not enough labelled examples to retrain safely.")
    result = train_and_evaluate(
        combined.review_text.tolist(), combined.sentiment.astype(int).tolist()
    )
    now = datetime.now(timezone.utc)
    version = now.strftime("%Y%m%dT%H%M%SZ")
    root = Path(output_dir)
    version_dir = root / "versions" / version
    version_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.selected_model, version_dir / "sentiment_model.joblib")
    joblib.dump(result.models, version_dir / "model_comparison.joblib")
    # Keep stable paths for the app while retaining immutable versioned artifacts.
    joblib.dump(result.selected_model, root / "sentiment_model.joblib")
    joblib.dump(result.models, root / "model_comparison.joblib")
    report = {
        "model_version": version,
        "selected_model": result.selected_name,
        "base_dataset_audit": audit,
        "human_feedback_rows_used": len(corrected),
        "training_rows_after_merge": len(combined),
        "validation_comparison": result.comparison,
        "held_out_test_comparison": result.test_comparison,
        "held_out_test": result.test_metrics,
        "trained_at": now.isoformat(),
    }
    (version_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (root / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    db = get_session()
    try:
        db.add(ModelRun(
            model_name=result.selected_name, model_version=version,
            dataset_rows=len(combined),
            accuracy=result.test_metrics["accuracy"], f1=result.test_metrics["f1"],
            artifact_path=str(version_dir / "sentiment_model.joblib"),
        ))
        db.commit()
    finally:
        db.close()
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/Reviews.csv")
    parser.add_argument("--output", default="artifacts")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.output), indent=2))

if __name__ == "__main__":
    main()
