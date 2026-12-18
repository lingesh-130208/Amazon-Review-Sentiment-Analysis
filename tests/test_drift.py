def test_monitoring_snapshot_has_expected_shape(monkeypatch):
    import src.drift as drift
    class Result:
        def all(self): return []
    class FakeDB:
        def scalar(self, query): return 0
        def execute(self, query): return Result()
        def scalars(self, query): return Result()
        def close(self): pass
    monkeypatch.setattr(drift, "get_session", lambda: FakeDB())
    result = drift.monitoring_snapshot()
    assert result["total_reviews"] == 0
    assert result["feedback_accuracy"] is None
    assert result["alerts"] == []
