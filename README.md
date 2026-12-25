# Amazon Product Review Intelligence

A real-data sentiment-analysis and review-operations platform. The repository contains a trained Scikit-learn model, repeatable training/evaluation, a Streamlit operations UI, a FastAPI inference/ingestion service, persistent review storage, authenticated feedback, monitoring, Docker packaging, and an optional transformer fine-tuning pipeline.

## Internship scope implemented

- Load and clean real review text.
- Convert text to numerical features using TF-IDF.
- Stratified train/validation/test evaluation with leakage-safe preprocessing.
- Compare Scikit-learn classifiers and select by validation F1.
- Predict previously unseen review text.
- Report accuracy, precision, recall, F1 and confusion matrix.
- Keep the original Python, Pandas, NumPy and Scikit-learn workflow reproducible.

## Existing verified baseline

The committed `artifacts/evaluation_report.json` was produced by a successful full-corpus GitHub Actions training run. It records 568,454 source rows and 363,422 usable rows after cleaning/deduplication. The selected model is Linear SVM. All three fitted Scikit-learn candidates (Multinomial Naive Bayes, Logistic Regression and Linear SVM) are saved as deployable artifacts so the dashboard/API can switch models. The currently published evaluation report shown in the dashboard records held-out test metrics: accuracy 94.22%, precision 97.67%, recall 95.43%, F1 96.53%. The binary dataset is imbalanced, so consult macro-F1 and the class-level report rather than accuracy alone. Ratings are proxy labels, not human-annotated sentiment ground truth.

## Working application capabilities

- Single-review inference with selectable trained Naive Bayes, Logistic Regression and Linear SVM artifacts.
- Batch CSV prediction and result export.
- Incoming event form in Streamlit with validation, deduplication and persistent storage.
- FastAPI endpoint for authorised review-source webhooks.
- Authenticated review history, product sentiment aggregates and human feedback.
- Operational monitoring of prediction volume and accuracy on human-labelled feedback.
- Optional DistilBERT fine-tuning and inference path; it is not marked trained until a real training run produces its artifact and report.

## Quick start

```bash
pip install -r requirements-api.txt
streamlit run app.py
```

API:
```bash
# Set INGESTION_API_TOKEN and ADMIN_API_TOKEN first.
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

See [DEPLOYMENT.md](DEPLOYMENT.md) for Docker Compose, API examples, credentials, transformer training, persistence and source integration. For free public hosting of the Streamlit dashboard, follow [STREAMLIT_DEPLOY.md](STREAMLIT_DEPLOY.md) and deploy `app.py` on [Streamlit Community Cloud](https://share.streamlit.io/).

## Real-time data boundary

The service processes incoming review events immediately after they are submitted to the app or delivered by an authorised provider webhook. It does not claim to autonomously collect all Amazon reviews. Amazon's official Customer Feedback API returns review-topic/trend insights and is refreshed weekly; its documented marketplace list currently excludes India. For continuous individual review text, configure a provider that is authorised to supply it. The system does not bypass access controls or fabricate live records.

## Dataset

The model was trained on the historical Amazon Fine Food Reviews corpus (October 1999–October 2012). It is a real dataset but not a live feed and not representative of every Amazon product category. Raw data is not redistributed in this repository. See the [Kaggle dataset](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews) and its source terms.

## Tests

```bash
pytest -q
python -m compileall -q app.py api src tests
```

## Project layout

```text
app.py                       Streamlit operations dashboard
api/main.py                  FastAPI prediction and ingestion API
src/                         preprocessing, models, storage, ingestion, monitoring
src/deep_learning.py         optional DistilBERT fine-tuning
artifacts/                   trained Scikit-learn model and evaluation report
notebooks/                   Google Colab workflow
tests/                       automated tests
Dockerfile                   API container
docker-compose.yml           API + PostgreSQL local stack
```

## Responsible use

Predictions are decision support, not ground truth. Review star ratings are weak labels; sarcasm, domain shift, multilingual reviews and product-specific vocabulary can reduce performance. Human review is required before consequential product or moderation decisions. Keep secrets out of Git and use persistent managed storage in production.
