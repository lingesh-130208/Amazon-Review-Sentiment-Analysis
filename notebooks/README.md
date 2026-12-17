# Google Colab

Open `Amazon_Review_Sentiment_Analysis.ipynb` in Colab. The notebook uses the same label policy and evaluation protocol as the Python package.

It accepts either a CSV file uploaded to the Colab session or a CSV path already available in the runtime. It loads, cleans and labels the reviews; uses a stratified split; fits TF-IDF only on training rows; compares Scikit-learn classifiers on validation data; and reports accuracy and F1-score on the held-out test set.

The notebook contains no hard-coded performance numbers or artificial project dataset. Never place Kaggle API credentials in committed notebook cells.
