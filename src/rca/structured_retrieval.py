from __future__ import annotations

import math


class StructuredCaseRetriever:
    """
    Rule-based retrieval of historical RCA cases.

    Uses:
    - Service identity
    - Metric identity
    - Metric group
    - Anomaly magnitude
    - Direction of change

    Does not use TF-IDF, embeddings, vector databases,
    or cosine similarity.
    """

    def __init__(self):
        self.entries = []

    def fit(self, entries):
        self.entries = [
            entry for entry in entries
            if entry.get("features")
        ]
        return self

    @staticmethod
    def _feature_match(query_feature, historical_feature):
        if (
            query_feature.get("reliability") != "reliable"
            or historical_feature.get("reliability") != "reliable"
        ):
            return 0.0

        q_service = query_feature.get("service", "")
        h_service = historical_feature.get("service", "")

        q_metric = query_feature.get("metric", "")
        h_metric = historical_feature.get("metric", "")

        q_group = query_feature.get("group", "")
        h_group = historical_feature.get("group", "")

        if not q_group or q_group != h_group:
            return 0.0

        if q_service == h_service and q_metric == h_metric:
            match = 1.0
        elif q_service == h_service:
            match = 0.70
        else:
            match = 0.35

        q_score = max(
            0.0,
            float(query_feature.get("score", 0))
        )

        h_score = max(
            0.0,
            float(historical_feature.get("score", 0))
        )

        magnitude = math.exp(
            -abs(
                math.log(
                    (q_score + 0.1) / (h_score + 0.1)
                )
            )
        )

        q_change = query_feature.get("change")
        h_change = historical_feature.get("change")

        direction = 1.0 if q_change == h_change else 0.5

        return match * (
            0.65
            + 0.25 * magnitude
            + 0.10 * direction
        )

    def retrieve(self, query_features, k=5):
        if not query_features or k <= 0:
            return []

        ranked = []

        for entry in self.entries:
            historical_features = entry.get("features", [])

            if not historical_features:
                continue

            feature_scores = []

            for query_feature in query_features:
                matches = [
                    self._feature_match(
                        query_feature,
                        historical_feature
                    )
                    for historical_feature in historical_features
                ]

                best_match = max(matches, default=0.0)

                if best_match > 0:
                    feature_scores.append(best_match)

            if not feature_scores:
                continue

            score = sum(feature_scores) / len(query_features)

            if score > 0:
                ranked.append((entry, float(score)))

        ranked.sort(
            key=lambda item: (
                -item[1],
                str(item[0].get("case_id", ""))
            )
        )

        return ranked[:k]