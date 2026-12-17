"""Streamlit user interface for the trained sentiment classifier."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import DEFAULT_MODEL_PATH, load_model, predict_reviews

st.set_page_config(page_title="Amazon Review Sentiment", page_icon="🛍️", layout="wide")
st.title("Amazon Product Review Sentiment Analysis")
st.caption("Classify review text with a trained Scikit-learn model.")

model_path = Path(DEFAULT_MODEL_PATH)
report_path = model_path.parent / "evaluation_report.json"

if not model_path.is_file():
    st.warning(
        "A trained model is not available yet. This application does not create "
        "sample predictions. Download the real review dataset and run the training "
        "command shown below."
    )
    st.code(
        "pip install -r requirements.txt\n"
        "python -m src.train --data data/raw/Reviews.csv\n"
        "streamlit run app.py"
    )
    st.stop()


@st.cache_resource
def get_model(path: str):
    return load_model(path)


model = get_model(str(model_path))
single_tab, batch_tab, metrics_tab, method_tab = st.tabs(
    ["Single review", "Batch CSV", "Evaluation", "Methodology"]
)

with single_tab:
    st.subheader("Analyze a product review")
    review = st.text_area(
        "Review text",
        placeholder="Paste a real customer review...",
        height=150,
    )
    if st.button("Predict sentiment", type="primary", disabled=not review.strip()):
        prediction = predict_reviews(model, [review])[0]
        if prediction["sentiment"] == "positive":
            st.success("Predicted sentiment: POSITIVE")
        else:
            st.error("Predicted sentiment: NEGATIVE")
        if "decision_score" in prediction:
            st.caption(
                f"Linear decision margin: {prediction['decision_score']:.4f}. "
                "This is not a probability or confidence percentage."
            )

with batch_tab:
    st.subheader("Classify a CSV of reviews")
    uploaded = st.file_uploader("Upload a CSV containing review text", type=["csv"])
    if uploaded is not None:
        frame = pd.read_csv(uploaded)
        if frame.empty or len(frame.columns) == 0:
            st.error("The uploaded CSV is empty.")
        else:
            text_column = st.selectbox("Review text column", list(frame.columns))
            if st.button("Classify reviews", type="primary"):
                text = frame[text_column].fillna("").astype(str).str.strip()
                valid = text.ne("")
                if not valid.any():
                    st.error("No non-empty reviews were found in the selected column.")
                else:
                    predictions = predict_reviews(model, text.loc[valid].tolist())
                    output = frame.loc[valid].copy()
                    output["predicted_sentiment"] = [
                        item["sentiment"] for item in predictions
                    ]
                    st.dataframe(output, use_container_width=True)
                    st.download_button(
                        "Download predictions",
                        output.to_csv(index=False).encode("utf-8"),
                        "amazon_review_predictions.csv",
                        "text/csv",
                    )
                    st.caption(
                        f"Classified {len(output):,} reviews; "
                        f"skipped {int((~valid).sum()):,} empty rows."
                    )

with metrics_tab:
    st.subheader("Held-out test evaluation")
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        test = report["held_out_test"]
        st.write(f"Selected model: **{report['selected_model']}**")
        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{test['accuracy']:.4f}")
        col2.metric("F1-score", f"{test['f1']:.4f}")
        col3.metric("Test records", f"{test['test_rows']:,}")
        confusion = pd.DataFrame(
            test["confusion_matrix"],
            index=["Actual negative", "Actual positive"],
            columns=["Predicted negative", "Predicted positive"],
        )
        st.write("Confusion matrix")
        st.dataframe(confusion, use_container_width=True)
        st.write("Validation comparison")
        st.dataframe(pd.DataFrame(report["validation_comparison"]).T)
        st.caption("Metrics are read from the saved report produced by the training run.")
    else:
        st.info("No evaluation report exists. Run the training pipeline to generate genuine test metrics.")

with method_tab:
    st.markdown(
        """
        **Label construction**
        - 1–2 star ratings are mapped to negative.
        - 4–5 star ratings are mapped to positive.
        - 3-star neutral reviews are excluded.

        **Training safeguards**
        - Stratified training/test split.
        - TF-IDF vocabulary is fitted inside a Scikit-learn pipeline using training text only.
        - Candidate models are compared using validation F1.
        - The held-out test set is used only for final evaluation.

        **Limitations**
        - The selected public corpus contains food-product reviews.
        - Star ratings are proxy labels and can disagree with review wording.
        - The baseline is text-only and may not generalize to every Amazon category.
        - Predictions should support human analysis, not automatically determine product quality or moderate reviews.
        """
    )
