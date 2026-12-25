# Free deployment: Streamlit Community Cloud

This project is configured as a standard Streamlit app. Deploy it on **Streamlit Community Cloud (free)**; Railway is not required.

## Deploy once

1. Open https://share.streamlit.io/ and choose **Continue with GitHub**.
2. Authorize Streamlit to access this public repository.
3. Choose **Create app** → **Yup, I have an app**.
4. Enter:
   - Repository: `lingesh-130208/Amazon-Review-Sentiment-Analysis`
   - Branch: `main`
   - Main file path: `app.py`
   - App URL (suggested): `amazon-review-intelligence-lingesh` (if available)
5. Open **Advanced settings** and select **Python 3.11** if offered, then deploy.

Official deployment guide: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Important notes

- The repository is public, so a Community Cloud app deployed from it is public by default. Do not add private customer data or credentials.
- No paid Railway service, external database, API token, or paid add-on is required for the demo dashboard.
- The app uses the committed Scikit-learn model artifacts. Its review history uses SQLite at `data/reviews.db`; Community Cloud's local filesystem is not a durable database, so treat submitted review history as demo data and do not promise permanent retention.
- The dashboard can classify entered review text and analyze uploaded CSV files. It does **not** automatically scrape Amazon or receive a live Amazon review feed. Live ingestion requires a separately configured authorized provider.
- If deployment fails, open the app's **Manage app → Logs** page and use the first traceback to diagnose the dependency or startup issue. Streamlit's deployment logs are visible to repository writers.

## After deployment

Copy the actual `https://….streamlit.app` URL shown by Community Cloud into the LinkedIn post. Do not use the old Railway URL; that deployment is no longer active.
