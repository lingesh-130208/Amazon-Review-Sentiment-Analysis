import pandas as pd
import pytest

from src.preprocessing import normalize_text, prepare_reviews


def test_normalize_text_removes_html_and_collapses_whitespace():
    assert normalize_text("<b>Great</b>   product") == "Great product"


def test_prepare_reviews_maps_labels_and_excludes_neutral():
    frame = pd.DataFrame({
        "Text": ["excellent item", "terrible item", "average item"] * 7,
        "Score": [5, 1, 3] * 7,
    })
    cleaned, audit = prepare_reviews(frame)
    assert set(cleaned["sentiment"].unique()) == {0, 1}
    assert len(cleaned) == 14
    assert audit["neutral_excluded"] == 7
    assert audit["usable_rows"] == 14


def test_missing_required_column_raises():
    with pytest.raises(ValueError, match="Missing required column"):
        prepare_reviews(pd.DataFrame({"review": ["some words"]}))
