from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity


BASE_DIR = Path(__file__).resolve().parent.parent


class GourmetRecommender:

    def __init__(self):

        self.products = joblib.load(
            BASE_DIR / "data/products.joblib"
        )

        self.artifacts = joblib.load(
            BASE_DIR / "models/model_artifacts.joblib"
        )

        self.matrix = load_npz(
            BASE_DIR / "models/tfidf_matrix.npz"
        )

        self.product_to_index = self.artifacts[
            "product_to_index"
        ]

        self.user_history = self.artifacts["user_history"]
        self.seen_history = self.artifacts["seen_history"]
        self.valid_vectors = self.artifacts["valid_vectors"]

        self.popularity_scores = self.artifacts[
            "popularity_scores"
        ]

        self.alpha = self.artifacts["alpha"]

    def get_users(self):

        return sorted(self.user_history.keys())

    def get_user_history(self, user_id):

        product_ids = self.user_history.get(
            user_id, []
        )

        return self.products[
            self.products["parent_asin"].isin(product_ids)
        ].copy()

    def recommend(
        self,
        user_id,
        method="hybrid",
        top_k=5
    ):

        if user_id not in self.user_history:
            return pd.DataFrame()

        liked_products = self.user_history[user_id]

        indices = [
            self.product_to_index[asin]
            for asin in liked_products
            if asin in self.product_to_index
            and self.valid_vectors[
                self.product_to_index[asin]
            ]
        ]

        if not indices:
            return pd.DataFrame()

        profile = np.asarray(
            self.matrix[indices].mean(axis=0)
        )

        content_scores = cosine_similarity(
            profile,
            self.matrix
        ).ravel()

        if method == "hybrid":

            scores = (
                self.alpha * content_scores
                + (1 - self.alpha)
                * self.popularity_scores
            )

        elif method == "content":

            scores = content_scores.copy()

        elif method == "popularity":

            scores = self.popularity_scores.copy()

        else:

            raise ValueError("Invalid recommendation method")

        seen = (
            self.seen_history.get(user_id, set())
            | set(liked_products)
        )

        for asin in seen:

            if asin in self.product_to_index:

                scores[
                    self.product_to_index[asin]
                ] = -np.inf

        scores[~self.valid_vectors] = -np.inf

        ranked = np.argsort(-scores)

        top_indices = [
            idx for idx in ranked
            if np.isfinite(scores[idx])
        ][:top_k]

        results = self.products.iloc[
            top_indices
        ].copy()

        results["content_similarity"] = (
            content_scores[top_indices]
        )

        results["popularity_score"] = (
            self.popularity_scores[top_indices]
        )

        results["recommendation_score"] = (
            scores[top_indices]
        )

        return results.reset_index(drop=True)