"""Token-level linear-model explanation using actual TF-IDF feature contributions."""
from __future__ import annotations
from typing import Any

def explain_prediction(model: Any, text: str, top_k: int = 8) -> dict:
    if not text or not text.strip():
        raise ValueError("Review text cannot be empty.")
    if top_k < 1 or top_k > 30:
        raise ValueError("top_k must be between 1 and 30.")
    if not hasattr(model, "named_steps") or "tfidf" not in model.named_steps:
        raise ValueError("Explanation is supported for TF-IDF pipelines only.")
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "coef_"):
        raise ValueError("The selected classifier does not expose linear feature weights.")
    matrix = vectorizer.transform([text])
    names = vectorizer.get_feature_names_out()
    raw_weights = classifier.coef_
    # Binary linear classifiers expose one separating row; MultinomialNB exposes one row per class.
    weights = raw_weights[1] - raw_weights[0] if raw_weights.shape[0] == 2 else raw_weights[0]
    indices = matrix.indices
    contributions = matrix.data * weights[indices]
    terms = [(str(names[index]), float(value)) for index, value in zip(indices, contributions)]
    positive = sorted((item for item in terms if item[1] > 0), key=lambda item: item[1], reverse=True)[:top_k]
    negative = sorted((item for item in terms if item[1] < 0), key=lambda item: item[1])[:top_k]
    prediction = int(model.predict([text])[0])
    return {
        "predicted_sentiment": "positive" if prediction == 1 else "negative",
        "positive_drivers": [{"term": term, "contribution": score} for term, score in positive],
        "negative_drivers": [{"term": term, "contribution": score} for term, score in negative],
        "method": "TF-IDF value multiplied by the fitted linear classifier coefficient",
        "warning": "Feature contributions explain this model's linear decision; they are not causal explanations or proof of review truth.",
    }
