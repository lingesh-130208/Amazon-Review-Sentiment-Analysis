"""Unsupervised NMF theme discovery over persisted incoming reviews."""
from __future__ import annotations
from collections import Counter
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

def discover_themes(reviews: list[dict], n_topics: int = 5, top_terms: int = 8) -> dict:
    if len(reviews) < 20:
        raise ValueError("At least 20 stored reviews are required for theme discovery.")
    texts = [str(item["review_text"]).strip() for item in reviews]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 min_df=2, max_features=5000, max_df=0.98)
    matrix = vectorizer.fit_transform(texts)
    if matrix.shape[1] < 2:
        raise ValueError("Not enough repeated vocabulary to discover review themes.")
    count = min(n_topics, matrix.shape[0], matrix.shape[1])
    model = NMF(n_components=count, init="nndsvda", random_state=42, max_iter=300)
    weights = model.fit_transform(matrix)
    terms = vectorizer.get_feature_names_out()
    assignments = weights.argmax(axis=1)
    results = []
    for topic_id, component in enumerate(model.components_):
        top_indices = component.argsort()[::-1][:top_terms]
        selected = [i for i, assignment in enumerate(assignments) if assignment == topic_id]
        sentiments = Counter(str(reviews[i].get("sentiment", "unknown")) for i in selected)
        results.append({
            "topic_id": topic_id,
            "terms": [str(terms[index]) for index in top_indices],
            "review_count": len(selected),
            "positive_reviews": sentiments.get("positive", 0),
            "negative_reviews": sentiments.get("negative", 0),
        })
    return {
        "method": "TF-IDF + non-negative matrix factorisation (NMF)",
        "review_count": len(reviews),
        "topics": sorted(results, key=lambda item: item["review_count"], reverse=True),
        "note": "Topics are unsupervised word clusters, not verified product aspects or causal explanations.",
    }
