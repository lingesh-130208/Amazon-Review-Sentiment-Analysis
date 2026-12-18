"""Lazy transformer inference for a fine-tuned local DistilBERT artifact."""
from __future__ import annotations
from pathlib import Path
from typing import Any

def load_transformer(model_dir: str = "artifacts/distilbert-amazon-reviews") -> Any:
    path = Path(model_dir)
    if not path.is_dir() or not (path / "config.json").is_file():
        raise FileNotFoundError(f"No fine-tuned transformer artifact at {path}. Run src.train_transformer first.")
    from transformers import pipeline
    import torch
    return pipeline("text-classification", model=str(path), tokenizer=str(path),
                    device=0 if torch.cuda.is_available() else -1, truncation=True)

def predict_transformer(classifier: Any, texts: list[str]) -> list[dict]:
    cleaned = [str(x).strip() for x in texts]
    if not cleaned or any(not x for x in cleaned):
        raise ValueError("Provide non-empty review text.")
    raw = classifier(cleaned, batch_size=16)
    return [{"sentiment": str(item["label"]).lower(), "score": float(item["score"])} for item in raw]
