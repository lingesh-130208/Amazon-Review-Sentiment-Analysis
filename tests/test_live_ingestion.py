import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from src.live_ingestion import ingest_review
from src.storage import Base, Review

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

def test_ingestion_scores_persists_and_deduplicates(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    monkeypatch.setattr("src.live_ingestion.get_session", session_factory)
    event = {"review_text": "A genuinely useful review", "source": "provider", "external_id": "evt-1"}
    first = ingest_review(event, FakeModel(), "unit-test-model")
    second = ingest_review(event, FakeModel(), "unit-test-model")
    assert first["duplicate"] is False
    assert first["sentiment"] == "positive"
    assert second["duplicate"] is True
    db = session_factory()
    try:
        rows = db.scalars(select(Review)).all()
        assert len(rows) == 1
        assert rows[0].model_name == "unit-test-model"
    finally:
        db.close()
        engine.dispose()
