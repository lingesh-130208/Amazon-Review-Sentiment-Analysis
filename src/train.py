"""Command-line training, model selection, final evaluation and persistence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from src.data import load_reviews
from src.modeling import train_and_evaluate
from src.preprocessing import prepare_reviews


def run_training(data_path: str, output_dir: str = "artifacts") -> dict:
    raw = load_reviews(data_path)
    prepared, audit = prepare_reviews(raw)
    result = train_and_evaluate(
        prepared["review_text"].tolist(), prepared["sentiment"].tolist()
    )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.selected_model, destination / "sentiment_model.joblib")
    joblib.dump(result.models, destination / "model_comparison.joblib")

    report = {
        "dataset": {"source_file": Path(data_path).name, "input_rows": len(raw), "audit": audit},
        "label_policy": {
            "negative": "1-2 stars",
            "neutral": "3 stars excluded",
            "positive": "4-5 stars",
        },
        "selection_metric": "validation F1",
        "selected_model": result.selected_name,
        "validation_comparison": result.comparison,
        "held_out_test_comparison": result.test_comparison,
        "held_out_test": result.test_metrics,
    }
    (destination / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/Reviews.csv")
    parser.add_argument("--output", default="artifacts")
    arguments = parser.parse_args()
    run_training(arguments.data, arguments.output)


if __name__ == "__main__":
    main()
