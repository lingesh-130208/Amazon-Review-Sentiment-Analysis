import pandas as pd
import pytest

from src.preprocessing import normalize_text, prepare_reviews


def test_normalize_text_removes_html_and_collapses_whitespace():
    assert normalize_text("<b>Great</b>   product") == "Great product"


def test_prepare_reviews_maps_labels_excludes_neutral_and_deduplicates():
    positive = [f"excellent item number {index}" for index in range(20)]
    negative = [f"terrible item number {index}" for index in range(20)]
    neutral = [f"average item number {index}" for index in range(7)]
    frame = pd.DataFrame({
        "Text": positive + negative + neutral + [positive[0]],
        "Score": [5] * 20 + [1] * 20 + [3] * 7 + [5],
    })
    cleaned, audit = prepare_reviews(frame)
    assert set(cleaned["sentiment"].unique()) == {0, 1}
    assert len(cleaned) == 40
    assert audit["neutral_excluded"] == 7
    assert audit["duplicate_rows_removed"] == 1
    assert audit["conflicting_duplicate_text_groups"] == 0
    assert audit["usable_rows"] == 40


def test_conflicting_duplicate_text_is_excluded():
    positive = [f"positive unique review {index}" for index in range(20)]
    negative = [f"negative unique review {index}" for index in range(20)]
    frame = pd.DataFrame({
        "Text": positive + negative + ["same text with different ratings"] * 2,
        "Score": [5] * 20 + [1] * 20 + [5, 1],
    })
    cleaned, audit = prepare_reviews(frame)
    assert len(cleaned) == 40
    assert audit["conflicting_duplicate_text_groups"] == 1
    assert audit["conflicting_duplicate_text_rows"] == 2


def test_missing_required_column_raises():
    with pytest.raises(ValueError, match="Missing required column"):
        prepare_reviews(pd.DataFrame({"review": ["some words"]}))
