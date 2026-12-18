from fastapi.testclient import TestClient
import api.main as api

class FakeModel:
    def predict(self, texts):
        return [1 for _ in texts]
    def decision_function(self, texts):
        return [0.75 for _ in texts]

def test_health_endpoint_reports_model_state(monkeypatch):
    monkeypatch.setattr(api, "_model", FakeModel())
    client = TestClient(api.app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True

def test_predict_endpoint_returns_real_model_output(monkeypatch):
    monkeypatch.setattr(api, "_model", FakeModel())
    client = TestClient(api.app)
    response = client.post("/v1/predict", json={"review_text": "excellent quality"})
    assert response.status_code == 200
    assert response.json()["results"][0]["sentiment"] == "positive"

def test_ingestion_requires_secret(monkeypatch):
    monkeypatch.delenv("INGESTION_API_TOKEN", raising=False)
    monkeypatch.setattr(api, "_model", FakeModel())
    client = TestClient(api.app)
    response = client.post("/v1/ingest", json={"review_text": "real incoming review"})
    assert response.status_code == 503
