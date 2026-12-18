
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class CaseRetriever:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=30000,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w[\w.-]+\b",
        )

        self.matrix = None
        self.entries = []

    def fit(self, entries):
        self.entries = list(entries)

        texts = [
            str(entry.get("summary", ""))
            for entry in self.entries
        ]

        valid_indices = [
            i for i, text in enumerate(texts)
            if text.strip()
        ]

        self.entries = [
            self.entries[i] for i in valid_indices
        ]

        texts = [
            texts[i] for i in valid_indices
        ]

        if not texts:
            self.matrix = None
            return self

        try:
            self.matrix = self.vectorizer.fit_transform(texts)

        except ValueError:
            # Handles empty vocabulary.
            self.matrix = None

        return self

    def retrieve(self, query, k=5):
        if (
            self.matrix is None
            or not isinstance(query, str)
            or not query.strip()
            or k <= 0
        ):
            return []

        try:
            query_matrix = self.vectorizer.transform([query])

        except ValueError:
            return []

        scores = cosine_similarity(
            query_matrix,
            self.matrix,
        ).ravel()

        order = scores.argsort()[::-1][:k]

        return [
            (self.entries[i], float(scores[i]))
            for i in order
            if scores[i] > 0
        ]
