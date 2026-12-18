"""Leakage-safe TF-IDF training and held-out evaluation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42


@dataclass
class TrainingResult:
    selected_name: str
    selected_model: Pipeline
    comparison: dict[str, dict[str, float]]
    test_metrics: dict[str, Any]
    models: dict[str, Pipeline]
    test_comparison: dict[str, dict[str, float]]


def build_pipeline(classifier: Any) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.98,
            max_features=100_000,
            sublinear_tf=True,
            dtype=np.float32,
        )),
        ("classifier", classifier),
    ])


def train_and_evaluate(
    texts: list[str] | np.ndarray,
    labels: list[int] | np.ndarray,
    *,
    test_size: float = 0.20,
    validation_size: float = 0.20,
    random_state: int = RANDOM_STATE,
) -> TrainingResult:
    """Compare candidate models on validation data and test the winner once.

    The data is split before any vectorizer is fitted. A validation split is
    drawn only from the training partition. Every final candidate is refitted
    on the training partition; the held-out test split is used only for final
    reporting and never for model selection.
    """
    x = np.asarray(texts, dtype=object)
    y = np.asarray(labels, dtype=np.int8)
    if len(x) != len(y) or len(x) < 20:
        raise ValueError("texts and labels must have equal length and at least 20 rows.")
    if set(np.unique(y).tolist()) != {0, 1}:
        raise ValueError("Both sentiment labels 0 and 1 must be present.")
    if not 0 < test_size < 0.5 or not 0 < validation_size < 0.5:
        raise ValueError("test_size and validation_size must be between 0 and 0.5.")

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, stratify=y, random_state=random_state
    )
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=validation_size,
        stratify=y_train, random_state=random_state
    )

    candidates = {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(
            C=2.0, max_iter=1000, class_weight="balanced",
            random_state=random_state
        ),
        "Linear SVM": LinearSVC(C=1.0, class_weight="balanced", random_state=random_state),
    }
    comparison: dict[str, dict[str, float]] = {}
    for name, classifier in candidates.items():
        model = build_pipeline(classifier)
        model.fit(x_fit, y_fit)
        prediction = model.predict(x_val)
        comparison[name] = {
            "accuracy": float(accuracy_score(y_val, prediction)),
            "f1": float(f1_score(y_val, prediction, zero_division=0)),
        }

    winner = max(comparison, key=lambda name: (comparison[name]["f1"], comparison[name]["accuracy"]))
    # Refit every candidate on the complete training partition so each model is usable.
    fitted_models: dict[str, Pipeline] = {}
    test_comparison: dict[str, dict[str, float]] = {}
    for name, classifier in candidates.items():
        fitted = build_pipeline(classifier)
        fitted.fit(x_train, y_train)
        fitted_models[name] = fitted
        candidate_prediction = fitted.predict(x_test)
        test_comparison[name] = {
            "accuracy": float(accuracy_score(y_test, candidate_prediction)),
            "precision": float(precision_score(y_test, candidate_prediction, zero_division=0)),
            "recall": float(recall_score(y_test, candidate_prediction, zero_division=0)),
            "f1": float(f1_score(y_test, candidate_prediction, zero_division=0)),
        }
    final_model = fitted_models[winner]
    y_pred = final_model.predict(x_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, y_pred, labels=[0, 1],
            target_names=["negative", "positive"],
            output_dict=True, zero_division=0
        ),
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "random_state": int(random_state),
    }
    return TrainingResult(winner, final_model, comparison, metrics, fitted_models, test_comparison)
