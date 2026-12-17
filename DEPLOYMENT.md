# Deployment guide

## Streamlit Community Cloud

The app is ready for Streamlit Community Cloud after the real-data training workflow completes and the trained model is committed under `artifacts/`.

1. Open https://share.streamlit.io/ and sign in with GitHub.
2. Choose **Create app** and select this repository.
3. Select branch `main`, main file `app.py`.
4. Deploy. Streamlit installs dependencies from `requirements.txt` and reads the committed model and evaluation report.
5. Verify single-review prediction, batch CSV classification, and the held-out metrics tab.

Do not deploy before `artifacts/sentiment_model.joblib` and `artifacts/evaluation_report.json` exist. The application intentionally refuses to fabricate predictions when the trained model is missing.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Updating the model

Use the GitHub Actions workflow **Train on real Amazon review data**. It downloads the public dataset, trains and evaluates the candidate models, then publishes the resulting model and evaluation report. The follow-up workflow commits the verified artifacts to `main`, which allows a connected Streamlit Community Cloud deployment to rebuild automatically.

Review the dataset version, cleaning audit, label policy, validation comparison, held-out metrics and model file size before relying on a new model.

## Operational safeguards

- Keep raw review datasets out of the Git repository.
- Never commit API tokens or credentials.
- Predictions are decision support, not ground truth.
- Monitor errors and category drift; retrain only with a versioned dataset and held-out evaluation.
