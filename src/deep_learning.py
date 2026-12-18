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
                          batch_size: int = 4, max_length: int = 192) -> dict[str, Any]:
    if len(texts) != len(labels) or len(texts) < 60 or set(labels) != {0, 1}:
        raise ValueError("Need at least 60 labelled reviews with both classes.")
    x_train, x_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=2, id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
    )
    def encode(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)
    def make_dataset(text, label):
        dataset = Dataset.from_dict({"text": text, "labels": label}).map(encode, batched=True)
        dataset = dataset.remove_columns(["text"])
        dataset.set_format("torch")
        return dataset
    train_ds = make_dataset(x_train, y_train)
    val_ds = make_dataset(x_val, y_val)
    test_ds = make_dataset(x_test, y_test)
    def metrics(eval_pred):
        logits, truth = eval_pred
        pred = np.argmax(logits, axis=1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, pred, average="binary", zero_division=0
        )
        return {"accuracy": accuracy_score(truth, pred), "precision": precision, "recall": recall, "f1": f1}
    import torch
    args = TrainingArguments(
        output_dir=output_dir, num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        gradient_accumulation_steps=2, gradient_checkpointing=True,
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1",
        greater_is_better=True, logging_steps=100,
        report_to="none", fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                      eval_dataset=val_ds, compute_metrics=metrics)
    trainer.train()
    # The test set is not used for checkpoint selection or early stopping.
    evaluation = trainer.evaluate(eval_dataset=test_ds, metric_key_prefix="test")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    report = {
        "model_type": "DistilBERT fine-tuned on supplied Amazon review labels",
        "base_model": base_model, "train_rows": len(x_train),
        "validation_rows": len(x_val), "test_rows": len(x_test),
        "epochs": epochs, "max_length": max_length, "held_out_test": evaluation,
        "artifact_dir": output_dir,
    }
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(output_dir, "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
