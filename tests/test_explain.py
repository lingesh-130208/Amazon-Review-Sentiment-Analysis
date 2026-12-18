import numpy as np
from src.modeling import train_and_evaluate
from src.explain import explain_prediction

def test_linear_explanation_returns_actual_feature_contributions():
    negative = [f"awful broken poor quality product {i}" for i in range(20)]
    positive = [f"excellent great reliable quality product {i}" for i in range(20)]
    texts = negative + positive
    labels = np.array([0] * 20 + [1] * 20)
    model = train_and_evaluate(texts, labels).selected_model
    result = explain_prediction(model, "excellent reliable quality", top_k=5)
    assert result["method"].startswith("TF-IDF")
    assert result["positive_drivers"]
    assert all(item["contribution"] > 0 for item in result["positive_drivers"])
