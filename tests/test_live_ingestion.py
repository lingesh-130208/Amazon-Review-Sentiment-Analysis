import pytest
from src.live_ingestion import ingest_review

class FakeModel:
    def predict(self, texts):
        return [1 for _ in texts]
    def decision_function(self, texts):
        return [0.8 for _ in texts]

def test_ingestion_rejects_empty_review():
    with pytest.raises(ValueError):
        ingest_review({"review_text": " "}, FakeModel())

def test_ingestion_rejects_oversized_review():
    with pytest.raises(ValueError):
        ingest_review({"review_text": "x" * 20001}, FakeModel())
