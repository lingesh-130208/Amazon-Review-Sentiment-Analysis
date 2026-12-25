"""Streamlit control centre for real review sentiment analysis."""
from __future__ import annotations

import json
import os
import hmac
import joblib
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import desc, select

from src.predict import DEFAULT_MODEL_PATH, load_model, predict_reviews
from src.live_ingestion import ingest_review
from src.storage import Feedback, Review, get_session, init_db
from src.drift import monitoring_snapshot
from src.explain import explain_prediction
from src.topic_modeling import discover_themes

st.set_page_config(page_title="Review Intelligence", page_icon="🛍️", layout="wide")

# Premium glassmorphism interface — presentation only; model logic and metrics remain unchanged.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --ink:#eaf1ff; --muted:#9aabc7; --line:rgba(148,172,211,.16); }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:radial-gradient(ellipse at 12% 0%,rgba(39,103,190,.22),transparent 34%),radial-gradient(ellipse at 92% 8%,rgba(111,65,190,.18),transparent 30%),linear-gradient(145deg,#07101f 0%,#0a1426 48%,#0c172b 100%); color:var(--ink); }
[data-testid="stHeader"] { background:rgba(7,16,31,.72); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0d1b31,#091426); border-right:1px solid var(--line); }
[data-testid="stSidebar"] * { color:#dce8ff; }
.block-container { max-width:1440px; padding-top:2.2rem; padding-bottom:3rem; }
.hero { position:relative; overflow:hidden; padding:30px 34px; margin:0 0 24px; border:1px solid rgba(135,173,235,.25); border-radius:24px; background:linear-gradient(115deg,rgba(24,53,91,.88),rgba(22,31,59,.82) 55%,rgba(58,39,91,.72)); box-shadow:0 22px 70px rgba(0,0,0,.28),inset 0 1px 0 rgba(255,255,255,.10); }
.hero:after { content:""; position:absolute; width:310px;height:310px;right:-90px;top:-170px;border-radius:50%;background:rgba(80,157,255,.18);filter:blur(8px); }
.eyebrow { color:#8fc5ff; font-size:11px; font-weight:800; letter-spacing:2.2px; text-transform:uppercase; margin-bottom:10px; }
.hero h1 { font-family:'Space Grotesk',sans-serif; font-size:clamp(28px,4vw,42px); line-height:1.1; letter-spacing:-1.5px; color:#f4f8ff; margin:0 0 10px; font-weight:700; }
.hero p { color:#b8c9e5; font-size:14px; margin:0; max-width:760px; }
.hero-pill { display:inline-block; margin-top:18px; padding:7px 12px; border:1px solid rgba(123,190,255,.28); border-radius:999px; color:#bfe1ff; background:rgba(51,129,213,.13); font-size:11px; font-weight:700; letter-spacing:.4px; }
h2,h3 { font-family:'Space Grotesk',sans-serif !important; color:#edf4ff !important; letter-spacing:-.35px; }
[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(26,44,72,.88),rgba(15,27,47,.82)); border:1px solid var(--line); padding:17px 18px; border-radius:17px; box-shadow:0 12px 28px rgba(0,0,0,.16),inset 0 1px 0 rgba(255,255,255,.06); }
[data-testid="stMetricLabel"] { color:#a9bbd7 !important; font-size:12px !important; }
[data-testid="stMetricValue"] { color:#f4f8ff !important; font-family:'Space Grotesk',sans-serif; font-size:28px !important; }
[data-testid="stTabs"] [role="tablist"] { gap:7px; border-bottom:1px solid var(--line); }
[data-testid="stTabs"] button[role="tab"] { border:1px solid transparent; border-radius:11px 11px 0 0; color:#9fb1ce; padding:10px 15px; }
[data-testid="stTabs"] button[aria-selected="true"] { color:#eaf4ff; background:rgba(61,126,204,.16); border-color:rgba(117,174,241,.25); }
.stButton>button,.stDownloadButton>button { border:1px solid rgba(122,177,245,.35); border-radius:11px; background:linear-gradient(135deg,#2878d4,#5b62d6); color:white; font-weight:700; box-shadow:0 8px 22px rgba(32,102,190,.22); transition:all .18s ease; }
.stButton>button:hover,.stDownloadButton>button:hover { border-color:#9bcaff; transform:translateY(-1px); box-shadow:0 12px 28px rgba(32,102,190,.3); }
.stTextInput input,.stTextArea textarea,.stSelectbox [data-baseweb="select"],.stFileUploader section { background:rgba(8,18,34,.72) !important; border-color:rgba(136,164,207,.25) !important; border-radius:12px !important; color:#edf4ff !important; }
[data-testid="stDataFrame"],[data-testid="stTable"] { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
[data-testid="stAlert"] { border-radius:13px; border:1px solid var(--line); }
hr { border-color:var(--line); } footer { visibility:hidden; }
@media(max-width:700px){ .block-container{padding:1rem .8rem 2rem;} .hero{padding:23px 20px;border-radius:18px;} [data-testid="stMetricValue"]{font-size:23px !important;} }
</style>
<div class="hero">
  <div class="eyebrow">REVIEW INTELLIGENCE PLATFORM · ML ANALYTICS</div>
  <h1>Amazon Product Review Intelligence</h1>
  <p>Turn customer feedback into clear product signals with sentiment classification, batch analysis, model evaluation and review monitoring.</p>
  <span class="hero-pill">● TRAINED ML PIPELINE &nbsp; · &nbsp; REVIEW ANALYTICS WORKSPACE</span>
</div>
""", unsafe_allow_html=True)

# Production deployments must set a dashboard password in the hosting platform's secret manager.
dashboard_password = os.getenv("DASHBOARD_PASSWORD")
if os.getenv("APP_ENV", "development").lower() == "production" and not dashboard_password:
    st.error("DASHBOARD_PASSWORD must be configured before running in production.")
    st.stop()
if dashboard_password:
    if not st.session_state.get("dashboard_authenticated", False):
        with st.form("dashboard_login"):
            entered = st.text_input("Dashboard password", type="password")
            login = st.form_submit_button("Sign in")
        if login and hmac.compare_digest(entered, dashboard_password):
            st.session_state["dashboard_authenticated"] = True
            st.rerun()
        elif login:
            st.error("Incorrect password.")
        st.stop()
else:
    st.warning("Development mode: dashboard authentication is disabled. Set DASHBOARD_PASSWORD before deployment.")

model_path = Path(DEFAULT_MODEL_PATH)
report_path = model_path.parent / "evaluation_report.json"
comparison_path = model_path.parent / "model_comparison.joblib"
transformer_path = Path("artifacts/distilbert-amazon-reviews")

if not model_path.is_file():
    st.error("The trained Scikit-learn model artifact is missing. No sample predictions are generated.")
    st.code("python -m src.train --data data/raw/Reviews.csv\nstreamlit run app.py")
    st.stop()

@st.cache_resource
def get_model(path: str):
    return load_model(path)

@st.cache_resource
def get_transformer(path: str):
    from src.deep_predict import load_transformer
    return load_transformer(path)

model = get_model(str(model_path))
if comparison_path.is_file():
    available_models = joblib.load(comparison_path)
else:
    available_models = {"Selected trained model": model}
selected_model_name = st.sidebar.selectbox("Active classifier", list(available_models.keys()),
                                           index=list(available_models.keys()).index("Linear SVM") if "Linear SVM" in available_models else 0)
model = available_models[selected_model_name]
st.sidebar.caption("All displayed models are fitted artifacts from the same reproducible training run.")
init_db()

tabs = st.tabs(["Live prediction", "Batch analysis", "Live operations", "Deep learning", "Evaluation", "Methodology"])

with tabs[0]:
    st.subheader("Instant review inference")
    review = st.text_area("Review text", placeholder="Enter a real customer review...", height=150, key="single_review")
    if st.button("Analyse review", type="primary", disabled=not review.strip()):
        result = predict_reviews(model, [review])[0]
        if result["sentiment"] == "positive":
            st.success("POSITIVE")
        else:
            st.error("NEGATIVE")
        if "decision_score" in result:
            st.metric("Linear decision margin", f"{result['decision_score']:.4f}")
            st.caption("A decision margin is not a calibrated probability.")
        try:
            explanation = explain_prediction(model, review)
            left, right = st.columns(2)
            left.write("Positive evidence")
            left.dataframe(pd.DataFrame(explanation["positive_drivers"]), use_container_width=True)
            right.write("Negative evidence")
            right.dataframe(pd.DataFrame(explanation["negative_drivers"]), use_container_width=True)
            st.caption(explanation["warning"])
        except ValueError as exc:
            st.info(f"Explanation unavailable: {exc}")
        st.caption(f"Model: {selected_model_name} / Scikit-learn pipeline")

with tabs[1]:
    st.subheader("Batch review classification")
    uploaded = st.file_uploader("Upload CSV with review text", type=["csv"], key="batch_file")
    if uploaded is not None:
        frame = pd.read_csv(uploaded)
        if frame.empty:
            st.error("The uploaded CSV has no rows.")
        else:
            column = st.selectbox("Review text column", list(frame.columns))
            if st.button("Classify CSV", type="primary"):
                text = frame[column].fillna("").astype(str).str.strip()
                valid = text.ne("")
                if not valid.any():
                    st.error("No non-empty review text was found.")
                else:
                    outputs = predict_reviews(model, text.loc[valid].tolist())
                    result = frame.loc[valid].copy()
                    result["predicted_sentiment"] = [x["sentiment"] for x in outputs]
                    result["decision_score"] = [x.get("decision_score") for x in outputs]
                    st.dataframe(result, use_container_width=True)
                    st.download_button("Download analysed CSV", result.to_csv(index=False).encode("utf-8"),
                                       "review_sentiment_results.csv", "text/csv")
                    st.caption(f"Processed {len(result):,} rows; skipped {int((~valid).sum()):,} empty rows.")

with tabs[2]:
    st.subheader("Incoming review event ingestion")
    st.info("Submit a new review event here, or send authorised source events to the FastAPI endpoint POST /v1/ingest. This is live processing of received events; it does not scrape Amazon by itself.")
    with st.form("ingest_review_form"):
        product_id = st.text_input("Product ID / ASIN (optional)")
        product_name = st.text_input("Product name (optional)")
        source = st.text_input("Source", value="manual_dashboard")
        event_text = st.text_area("New review text", height=120)
        submitted = st.form_submit_button("Ingest and score event", type="primary")
    if submitted:
        try:
            event = {"review_text": event_text, "source": source, "product_id": product_id or None,
                     "product_name": product_name or None}
            saved = ingest_review(event, model, "amazon-food-linear-svm")
            if saved["duplicate"]:
                st.warning(f"Duplicate event detected. Existing review record #{saved['id']} was retained.")
            else:
                st.success(f"Review #{saved['id']} stored and scored as {saved['sentiment'].upper()}.")
        except ValueError as exc:
            st.error(str(exc))
    snapshot = monitoring_snapshot()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Stored reviews", snapshot["total_reviews"])
    c2.metric("Positive", snapshot["predicted_positive"])
    c3.metric("Negative", snapshot["predicted_negative"])
    c4.metric("Human-labelled feedback", snapshot["human_feedback_count"])
    if snapshot["feedback_accuracy"] is not None:
        st.metric("Accuracy on human feedback", f"{snapshot['feedback_accuracy']:.1%}")
    for alert in snapshot["alerts"]:
        st.warning(alert)
    st.caption(snapshot["monitoring_note"])
    if st.button("Discover themes in stored reviews"):
        db_for_topics = get_session()
        try:
            topic_rows = db_for_topics.scalars(select(Review).order_by(desc(Review.created_at)).limit(1000)).all()
            theme_input = [{"review_text": row.review_text, "sentiment": row.predicted_sentiment} for row in topic_rows]
            st.session_state["review_themes"] = discover_themes(theme_input)
        except ValueError as exc:
            st.warning(str(exc))
        finally:
            db_for_topics.close()
    if "review_themes" in st.session_state:
        st.subheader("Unsupervised review themes")
        st.caption(st.session_state["review_themes"]["note"])
        st.dataframe(pd.DataFrame(st.session_state["review_themes"]["topics"]), use_container_width=True)
    db = get_session()
    try:
        rows = db.scalars(select(Review).order_by(desc(Review.created_at)).limit(100)).all()
        if rows:
            history = pd.DataFrame([{"id": r.id, "source": r.source, "product": r.product_name or r.product_id,
                                     "sentiment": r.predicted_sentiment, "model": r.model_name,
                                     "created_at": r.created_at, "review": r.review_text} for r in rows])
            st.subheader("Latest stored events")
            st.dataframe(history, use_container_width=True)
            product_summary = history.dropna(subset=["product"]).groupby(["product", "sentiment"]).size().unstack(fill_value=0)
            if not product_summary.empty:
                st.subheader("Product sentiment counts (latest 100 events)")
                st.bar_chart(product_summary)
            st.subheader("Human review correction")
            options = {f"#{r.id} — {(r.product_name or r.product_id or 'Product')} — {r.predicted_sentiment}": r.id for r in rows}
            selected_label = st.selectbox("Select a stored review to label", list(options))
            with st.form("human_feedback_form"):
                corrected_label = st.radio("Human-verified sentiment", ["positive", "negative"], horizontal=True)
                correction_note = st.text_input("Correction note (optional)")
                feedback_submit = st.form_submit_button("Save human correction")
            if feedback_submit:
                feedback_row = Feedback(review_id=options[selected_label], true_sentiment=corrected_label,
                                        notes=correction_note or None)
                db.add(feedback_row)
                db.commit()
                st.success("Human correction saved. It is now available to the monitoring and feedback-retraining pipeline.")
    finally:
        db.close()

with tabs[3]:
    st.subheader("Deep-learning model")
    st.write("The optional DistilBERT pipeline fine-tunes a transformer on the labelled review dataset. It is a separate model artifact and is never represented as trained until its fine-tuning job has actually completed.")
    if (transformer_path / "config.json").is_file():
        st.success("Fine-tuned transformer artifact detected.")
        try:
            transformer = get_transformer(str(transformer_path))
            dl_text = st.text_area("Review for transformer inference", key="dl_text")
            if st.button("Run DistilBERT inference", disabled=not dl_text.strip()):
                from src.deep_predict import predict_transformer
                st.json(predict_transformer(transformer, [dl_text])[0])
        except Exception as exc:
            st.error(f"Transformer could not be loaded: {exc}")
    else:
        st.warning("No fine-tuned DistilBERT artifact exists yet. The training pipeline is implemented, but training must be run on a machine with sufficient RAM/compute.")
        st.code("pip install -r requirements-deep-learning.txt\npython -m src.train_transformer --data data/raw/Reviews.csv --epochs 2 --batch-size 8")

with tabs[4]:
    st.subheader("Held-out model evaluation")
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        test = report["held_out_test"]
        st.write(f"Selected model: **{report['selected_model']}**")
        cols = st.columns(4)
        cols[0].metric("Accuracy", f"{test['accuracy']:.2%}")
        cols[1].metric("Precision", f"{test['precision']:.2%}")
        cols[2].metric("Recall", f"{test['recall']:.2%}")
        cols[3].metric("F1-score", f"{test['f1']:.2%}")
        matrix = pd.DataFrame(test["confusion_matrix"], index=["Actual negative", "Actual positive"],
                              columns=["Predicted negative", "Predicted positive"])
        st.write("Confusion matrix")
        st.dataframe(matrix, use_container_width=True)
        st.write("Validation model comparison")
        st.dataframe(pd.DataFrame(report["validation_comparison"]).T, use_container_width=True)
        if "held_out_test_comparison" in report:
            st.write("Held-out test results for all trained candidates (diagnostic; winner was selected using validation only)")
            st.dataframe(pd.DataFrame(report["held_out_test_comparison"]).T, use_container_width=True)
        st.write("Dataset cleaning audit")
        st.json(report["dataset"]["audit"])
    else:
        st.warning("Evaluation report is missing; retrain to generate measured metrics.")

with tabs[5]:
    st.markdown("""
    **Supervised label policy**
    - 1–2 star ratings are negative.
    - 4–5 star ratings are positive.
    - 3-star neutral ratings are excluded from binary training.

    **Production safeguards**
    - TF-IDF is fitted only within the training pipeline.
    - Candidate models are selected on validation F1; the held-out test set is used once.
    - Incoming events are validated, hashed for deduplication, timestamped and persisted.
    - Human corrections are stored separately from model predictions.
    - Decision margins are not presented as calibrated probabilities.

    **Live data boundary**
    - The ingestion API accepts events from sources the operator is authorised to access.
    - Amazon does not provide unrestricted public access to all review text. Configure an authorised data provider or seller-authorised integration; do not scrape around access controls.
    - The historical Fine Food Reviews corpus is a training/evaluation dataset, not a live feed.
    """)
    st.code("uvicorn api.main:app --host 0.0.0.0 --port 8000")
    st.caption("API reference is available at /docs while the FastAPI service is running.")
