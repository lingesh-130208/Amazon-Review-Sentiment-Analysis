"""Dataset loading helpers."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

DEFAULT_DATA_PATH = Path("data/raw/Reviews.csv")


def load_reviews(path: str | Path | None = None) -> pd.DataFrame:
    """Load a review CSV from an explicit path or AMAZON_REVIEWS_CSV."""
    chosen = Path(path or os.getenv("AMAZON_REVIEWS_CSV", DEFAULT_DATA_PATH))
    if not chosen.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {chosen}. Download Reviews.csv from the "
            "Amazon Fine Food Reviews source and place it in data/raw/, "
            "or set AMAZON_REVIEWS_CSV."
        )
    frame = pd.read_csv(chosen, low_memory=False)
    if frame.empty:
        raise ValueError(f"Dataset is empty: {chosen}")
    return frame
