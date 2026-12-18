"""Optional DistilBERT fine-tuning pipeline for review sentiment.

This module requires the optional requirements-deep-learning.txt dependencies.
It performs actual supervised fine-tuning on the supplied labelled review data.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer,
    Trainer, TrainingArguments,
)

DEFAULT_BASE_MODEL = "distilbert-base-uncased"

def fine_tune_transformer(texts: list[str], labels: list[int], output_dir: str = "artifacts/distilbert-amazon-reviews",
                          base_model: str = DEFAULT_BASE_MODEL, epochs: int = 2,
                          batch_size: int = 8, max_length: int = 192) -> dict[str, Any]:
    if len(texts) != len(labels) or len(texts) < 40 or set(labels) != {0, 1}:
        raise ValueError("Need at least 40 labelled reviews with both classes.")
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=2, id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
    )
    def encode(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)
    train_ds = Dataset.from_dict({"text": x_train, "labels": y_train}).map(encode, batched=True)
    test_ds = Dataset.from_dict({"text": x_test, "labels": y_test}).map(encode, batched=True)
    train_ds = train_ds.remove_columns(["text"])
    test_ds = test_ds.remove_columns(["text"])
    train_ds.set_format("torch")
    test_ds.set_format("torch")
    def metrics(eval_pred):
        logits, truth = eval_pred
        pred = np.argmax(logits, axis=1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, pred, average="binary", zero_division=0
        )
        return {"accuracy": accuracy_score(truth, pred), "precision": precision, "recall": recall, "f1": f1}
    args = TrainingArguments(
        output_dir=output_dir, num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        evaluation_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1",
        greater_is_better=True, logging_steps=100,
        report_to="none", fp16=bool(__import__("torch").cuda.is_available()),
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=test_ds, compute_metrics=metrics)
    trainer.train()
    evaluation = trainer.evaluate()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    report = {
        "model_type": "DistilBERT fine-tuned on supplied Amazon review labels",
        "base_model": base_model, "train_rows": len(x_train), "test_rows": len(x_test),
        "epochs": epochs, "max_length": max_length, "evaluation": evaluation,
        "artifact_dir": output_dir,
    }
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir, "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
