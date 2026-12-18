import pytest
from src.topic_modeling import discover_themes

def test_theme_discovery_requires_sufficient_real_reviews():
    with pytest.raises(ValueError, match="At least 20"):
        discover_themes([{"review_text": "good", "sentiment": "positive"}])

def test_theme_discovery_returns_nmf_topics():
    reviews = []
    for i in range(15):
        reviews.append({"review_text": f"battery life lasts long battery quality {i}", "sentiment": "positive"})
        reviews.append({"review_text": f"screen display quality bright screen {i}", "sentiment": "negative"})
    result = discover_themes(reviews, n_topics=2)
    assert result["review_count"] == 30
    assert result["topics"]
    assert "NMF" in result["method"]
