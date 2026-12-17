# Amazon Product Review Sentiment Analysis

An end-to-end, reproducible machine-learning project that classifies Amazon product review text as **positive** or **negative**. This repository is designed for real review data and repeatable evaluation—not hard-coded demo predictions.

## Codomax Week 3 requirements

- Load and clean product-review text.
- Convert text into numerical features using TF-IDF.
- Create a stratified training/test split.
- Train Scikit-learn classification models.
- Predict sentiment for previously unseen reviews.
- Evaluate using accuracy and F1-score.
- Use Python, Google Colab, Pandas, NumPy and Scikit-learn.

## Dataset

Default source: [Amazon Fine Food Reviews on Kaggle](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews). A public mirror of the original CSV is available at [Hugging Face](https://huggingface.co/datasets/jhan21/amazon-food-reviews-dataset/blob/main/Reviews.csv). The corpus contains 568,454 historical food-product reviews (October 1999–October 2012), not every Amazon product category and not a live feed. Download `Reviews.csv` and place it at `data/raw/Reviews.csv`, or set `AMAZON_REVIEWS_CSV` to its path. Raw data and credentials are deliberately excluded from Git.

### Label policy

- 1–2 stars: negative (0)
- 4–5 stars: positive (1)
- 3 stars: neutral; excluded from binary classification
- Missing review text and invalid ratings are excluded and counted.
- Identical review text with conflicting binary labels is excluded as ambiguous. Remaining duplicate review text is deduplicated before splitting, preventing identical text from crossing train/test partitions.

Star ratings are proxy labels, not human-annotated sentiment ground truth. See limitations below.

## Setup

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train and evaluate

```bash
python -m src.train --data data/raw/Reviews.csv --output artifacts
```

The pipeline cleans data, performs a stratified split, compares Multinomial Naive Bayes, Logistic Regression and Linear SVM using validation F1, refits the selected model on the training partition, and evaluates once on the held-out test partition. TF-IDF is fitted inside the pipeline on training data only, preventing vocabulary leakage. The command saves `sentiment_model.joblib` and `evaluation_report.json`.

## Run the application

```bash
streamlit run app.py
```

Train first. The app intentionally does not produce predictions until a real trained model exists. It supports single-review classification and batch CSV classification, and displays saved test metrics only when a genuine evaluation report is present.

## Tests

```bash
pytest
```

## Full-dataset training on GitHub Actions

The workflow `.github/workflows/train-real-data.yml` downloads the public source CSV, validates its columns and file size, trains on the full available dataset, evaluates the held-out test split, and publishes the trained model plus its real evaluation report as a 30-day GitHub Actions artifact. Open the repository's **Actions** tab and select **Train on real Amazon review data** to inspect or rerun the workflow. Do not quote any metric until that workflow has completed successfully and the generated report has been inspected.

## Google Colab

Open `notebooks/Amazon_Review_Sentiment_Analysis.ipynb` in Google Colab. It will accept a CSV upload or a dataset path and reproduce the preprocessing, feature extraction, training and evaluation workflow. Never commit Kaggle API tokens.

## Repository layout

```text
app.py
src/                   reusable data, preprocessing, modeling and prediction code
notebooks/             Colab notebook
 tests/                 automated tests
data/raw/               local source dataset (git-ignored)
artifacts/              model and evaluation output (git-ignored)
reports/generated/      generated reports (git-ignored)
```

## Limitations and responsible use

- The selected corpus is food-product reviews; performance may differ on electronics, apparel, books and other categories.
- Ratings are weak labels and may disagree with the text's expressed sentiment.
- The baseline is text-only; it does not model product metadata, sarcasm, aspect-level sentiment or changing language.
- Predictions are model outputs, not verified facts about a product.
- Do not automatically publish, suppress or moderate customer reviews using this model without human review and a separate risk assessment.

## Reproducibility

The evaluation report records cleaning counts, class counts, selected model, validation comparison, held-out metrics and split seed. Do not publish performance numbers unless they come from a completed run on the stated dataset version and configuration.

## License and dataset attribution

Code is licensed under the MIT License. The dataset is not redistributed here; users must follow the current source dataset terms and attribution requirements.
