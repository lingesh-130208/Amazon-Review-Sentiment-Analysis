"""Review text cleaning and rating-derived binary sentiment labels."""
from __future__ import annotations

import re
from typing import Iterable

import pandas as pd

TEXT_COLUMNS = ("Text", "reviewText", "review_text", "Review", "review")
RATING_COLUMNS = ("Score", "score", "rating", "Rating", "stars")


def _find_column(columns: Iterable[str], candidates: tuple[str, ...]) -> str:
    available = list(columns)
    lookup = {str(column).strip().lower(): str(column) for column in available}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    raise ValueError(
        f"Missing required column. Expected one of {candidates}; "
        f"received columns: {available}"
    )


def normalize_text(value: object) -> str:
    """Remove markup, normalize whitespace, and retain meaningful punctuation."""
    if value is None or pd.isna(value):
        return ""
    text = str(value)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&(?:amp|lt|gt|quot|#39);", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def prepare_reviews(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return review_text/sentiment rows and an auditable cleaning summary.

    1-2 stars are negative (0), 4-5 are positive (1), and neutral 3-star
    reviews are excluded from this binary classification task.
    """
    if frame.empty:
        raise ValueError("The input dataset is empty.")
    text_col = _find_column(frame.columns, TEXT_COLUMNS)
    rating_col = _find_column(frame.columns, RATING_COLUMNS)

    work = pd.DataFrame({
        "review_text": frame[text_col].map(normalize_text),
        "rating": pd.to_numeric(frame[rating_col], errors="coerce"),
    })
    text_valid = work["review_text"].ne("")
    rating_valid = work["rating"].between(1, 5) & work["rating"].notna()
    valid = text_valid & rating_valid

    audit = {
        "input_rows": int(len(work)),
        "missing_or_empty_text": int((~text_valid).sum()),
        "invalid_rating": int((~rating_valid).sum()),
        "neutral_excluded": int((valid & work["rating"].eq(3)).sum()),
    }
    work = work.loc[valid & work["rating"].ne(3)].copy()
    work["sentiment"] = work["rating"].ge(4).astype("int8")
    label_counts = work.groupby("review_text")["sentiment"].nunique()
    conflicting_texts = set(label_counts[label_counts > 1].index)
    audit["conflicting_duplicate_text_groups"] = int(len(conflicting_texts))
    audit["conflicting_duplicate_text_rows"] = int(
        work["review_text"].isin(conflicting_texts).sum()
    )
    work = work.loc[~work["review_text"].isin(conflicting_texts)].copy()
    before = len(work)
    work = work.drop_duplicates(subset=["review_text"])
    audit["duplicate_rows_removed"] = int(before - len(work))
    work = work[["review_text", "sentiment"]].reset_index(drop=True)
    audit["usable_rows"] = int(len(work))
    audit["positive_rows"] = int(work["sentiment"].sum())
    audit["negative_rows"] = int(len(work) - work["sentiment"].sum())

    if len(work) < 20 or work["sentiment"].nunique() != 2:
        raise ValueError("At least 20 usable reviews with both sentiment classes are required.")
    return work, audit
