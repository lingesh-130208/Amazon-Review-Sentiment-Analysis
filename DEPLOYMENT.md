# Deployment and operations guide

This repository contains a deployable Streamlit application and a FastAPI service. It does not claim that an Amazon review feed is active until an authorised source is configured.

## 1. Run locally

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-api.txt
streamlit run app.py
```

The trained Scikit-learn artifact and evaluation report are already committed under `artifacts/`. The Streamlit UI includes single review inference, CSV batch analysis, persisted event ingestion, operational monitoring, model evaluation, and a deep-learning model status/inference page.

## 2. Run the API

Set `INGESTION_API_TOKEN`, `ADMIN_API_TOKEN`, `API_ACCESS_TOKEN`, and `DASHBOARD_PASSWORD` before production. Use long random values; never commit real secrets.

PowerShell:
```powershell
$env:INGESTION_API_TOKEN = "replace-with-a-long-random-token"
$env:ADMIN_API_TOKEN = "replace-with-another-long-random-token"
$env:API_ACCESS_TOKEN = "replace-with-a-third-long-random-token"
$env:DATABASE_URL = "sqlite:///./data/reviews.db"
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the OpenAPI reference.

- `POST /v1/predict`: immediate inference on new text (send `X-API-Token` in production).
- `POST /v1/explain`: token-level TF-IDF/linear-model evidence for a prediction (send `X-API-Token` in production).
- `GET /v1/analytics/themes`: authenticated NMF theme discovery over stored reviews.
- `GET /v1/analytics/products`: authenticated product sentiment aggregates.
- `POST /v1/ingest`: authenticated incoming review event, scored and persisted.
- `GET /v1/reviews`: authenticated review history.
- `GET /v1/analytics/products`: authenticated product sentiment aggregates.
- `POST /v1/reviews/{id}/feedback`: authenticated human correction.
- `GET /v1/monitoring`: authenticated prediction volume and feedback accuracy.
- `POST /v1/predict/transformer`: inference only when the fine-tuned DistilBERT artifact is installed.

Example event:
```bash
curl -X POST http://127.0.0.1:8000/v1/ingest \
  -H "Content-Type: application/json" \
  -H "X-Ingestion-Token: $INGESTION_API_TOKEN" \
  -d '{"source":"authorised_provider","external_id":"review-123","product_id":"B000000000","review_text":"The product works very well."}'
```

For a real integration, configure an authorised provider to POST each event to this endpoint. The API validates input, deduplicates by source and external ID/text, scores the review and stores it with its model version.

## 3. Docker deployment

```bash
export INGESTION_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export ADMIN_API_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export API_ACCESS_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export DASHBOARD_PASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe(24))')"
export POSTGRES_PASSWORD="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose up --build
```

The Compose stack runs the Streamlit dashboard at port 8501, the FastAPI service at port 8000, and PostgreSQL. Both app containers share the persistent database and read-only trained-model artifacts. Mount the trained `artifacts/` directory read-only. Configure a persistent volume for PostgreSQL and store secrets in the deployment platform's secret manager.

## 4. Optional deep-learning fine-tuning

The DistilBERT pipeline is implemented separately so normal app/API installation stays lightweight.

```bash
pip install -r requirements-deep-learning.txt
python -m src.train_transformer --data data/raw/Reviews.csv --epochs 2 --batch-size 4 --max-length 192
```

Fine-tuning 363k+ usable reviews is compute-intensive. Use a CUDA GPU with sufficient VRAM for practical training; reduce batch size or max sequence length when necessary. The pipeline saves a model, tokenizer and measured evaluation report under `artifacts/distilbert-amazon-reviews/`. The app/API only exposes transformer inference after that artifact exists. Do not report the transformer as trained before a successful run and review of its metrics.

## 5. Real Amazon data: important access boundary

Amazon's official Selling Partner Customer Feedback API provides review-topic and trend insights for eligible seller/vendor accounts and supported marketplaces. It is **not a continuous raw review-text firehose**: Amazon documents the data as refreshed weekly and currently lists US, UK, France, Italy, Germany, Spain and Japan availability. India is not listed in the current availability list. See the [official Customer Feedback API documentation](https://developer-docs.amazon/sp-api/docs/customer-feedback-api).

For continuous individual review text, connect a third-party provider that is authorised to supply that data, or another source for which you have explicit permission. Configure that provider to push events to `POST /v1/ingest`. This repository does not bypass Amazon access controls or scrape restricted pages. Until a provider is configured, the system processes new reviews submitted through the app/API in real time, but does not automatically discover new Amazon reviews.

## 6. Persistence, monitoring and model lifecycle

- SQLite is suitable for local development. Use PostgreSQL for deployment.
- Persist the database volume; container-local filesystems may be ephemeral.
- Human feedback is stored separately from model predictions and protected by `ADMIN_API_TOKEN`. Use `python -m src.train_with_feedback --data data/raw/Reviews.csv` to retrain the baseline with the latest human-verified corrections; the script keeps a timestamped model version and a held-out evaluation report.
- Monitoring reports review volume, prediction mix and measured accuracy on human-labelled feedback. Prediction mix alone is not proof of model drift.
- Retraining must use reviewed labels and a new held-out evaluation. Do not silently overwrite a model without checking its report and version.
- Back up the database and model artifacts; rotate ingestion/admin tokens.

## 7. Tests

```bash
pip install -r requirements-api.txt
pytest -q
python -m compileall -q app.py api src tests
```

CI runs these checks on pull requests and pushes to the default branch.
