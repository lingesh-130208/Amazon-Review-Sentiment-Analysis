"""Fine-tune DistilBERT on the real review dataset."""
from __future__ import annotations
import argparse
from src.data import load_reviews
from src.preprocessing import prepare_reviews
from src.deep_learning import fine_tune_transformer

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/Reviews.csv")
    parser.add_argument("--output", default="artifacts/distilbert-amazon-reviews")
    parser.add_argument("--base-model", default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=192)
    args = parser.parse_args()
    prepared, audit = prepare_reviews(load_reviews(args.data))
    report = fine_tune_transformer(
        prepared.review_text.tolist(), prepared.sentiment.astype(int).tolist(),
        args.output, args.base_model, args.epochs, args.batch_size, args.max_length,
    )
    report["dataset_audit"] = audit
    print(report)

if __name__ == "__main__":
    main()
