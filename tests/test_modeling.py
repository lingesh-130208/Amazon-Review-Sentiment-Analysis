import numpy as np
import pytest

from src.modeling import train_and_evaluate
from src.predict import predict_reviews


def make_small_corpus():
    negative = [
        "awful quality broken item",
        "very poor product not working",
        "terrible waste of money",
        "bad quality and disappointing",
        "arrived damaged and unusable",
        "I regret buying this item",
        "poor performance and bad design",
        "not worth the price at all",
        "cheap material broke quickly",
        "worst purchase very unhappy",
    ] * 4
    positive = [
        "excellent quality works perfectly",
        "very good product highly recommend",
        "great value and wonderful quality",
        "love this item works very well",
        "fantastic purchase very happy",
        "reliable product and easy to use",
        "excellent design and great performance",
        "perfect item worth the money",
        "beautiful quality and fast delivery",
        "happy with this great product",
    ] * 4
    return negative + positive, np.array([0] * len(negative) + [1] * len(positive))


def test_models_train_and_produce_test_metrics():
    texts, labels = make_small_corpus()
    result = train_and_evaluate(texts, labels)
    assert 0.0 <= result.test_metrics["accuracy"] <= 1.0
    assert 0.0 <= result.test_metrics["f1"] <= 1.0
    assert result.test_metrics["test_rows"] > 0
    expected_models = {"Multinomial Naive Bayes", "Logistic Regression", "Linear SVM"}
    assert set(result.comparison) == expected_models
    assert set(result.models) == expected_models
    assert set(result.test_comparison) == expected_models
    predictions = predict_reviews(
        result.selected_model,
        ["excellent quality item", "awful broken product"],
    )
    assert len(predictions) == 2
    assert all(item["sentiment"] in {"positive", "negative"} for item in predictions)


def test_predict_rejects_empty_input():
    texts, labels = make_small_corpus()
    model = train_and_evaluate(texts, labels).selected_model
    with pytest.raises(ValueError):
        predict_reviews(model, ["  "])
