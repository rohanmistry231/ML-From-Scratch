"""
Collaborative Filtering — From Scratch
========================================
User-based and Item-based Collaborative Filtering
using cosine similarity and mean-centered ratings.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class CollaborativeFiltering:
    """
    Collaborative Filtering for recommendation systems.

    Supports both user-based and item-based approaches using
    cosine similarity (optionally mean-centered for bias correction).

    Parameters
    ----------
    method : str, default='user'
        'user' for user-based CF, 'item' for item-based CF.
    k : int, default=5
        Number of nearest neighbors to consider when predicting.
    min_similarity : float, default=0.0
        Minimum similarity threshold for considering a neighbor.

    Attributes
    ----------
    n_users_ : int
        Number of users in the training data.
    n_items_ : int
        Number of items in the training data.
    rating_matrix_ : np.ndarray of shape (n_users, n_items)
        The training rating matrix (with zeros for unknown ratings).
    user_means_ : np.ndarray of shape (n_users,)
        Mean rating per user.
    item_means_ : np.ndarray of shape (n_items,)
        Mean rating per item.
    similarity_matrix_ : np.ndarray
        Pairwise similarity matrix (users or items depending on method).
    """

    def __init__(self, method: str = 'user', k: int = 5, min_similarity: float = 0.0):
        self.method = method.lower()
        self.k = k
        self.min_similarity = min_similarity
        self.rating_matrix_ = None
        self.n_users_ = 0
        self.n_items_ = 0
        self.user_means_ = None
        self.item_means_ = None
        self.similarity_matrix_ = None

    def fit(self, X: np.ndarray) -> "CollaborativeFiltering":
        """
        Fit the collaborative filtering model.

        X is a (n_users, n_items) rating matrix where 0 or NaN means unknown.

        Parameters
        ----------
        X : np.ndarray of shape (n_users, n_items)
            Rating matrix with known ratings > 0.

        Returns
        -------
        self
        """
        self.rating_matrix_ = np.array(X, dtype=np.float64)
        self.rating_matrix_[np.isnan(self.rating_matrix_)] = 0.0
        self.n_users_, self.n_items_ = self.rating_matrix_.shape

        nonzero_mask = self.rating_matrix_ > 0

        self.user_means_ = np.zeros(self.n_users_)
        for i in range(self.n_users_):
            ratings = self.rating_matrix_[i, nonzero_mask[i]]
            self.user_means_[i] = np.mean(ratings) if len(ratings) > 0 else 0.0

        self.item_means_ = np.zeros(self.n_items_)
        for j in range(self.n_items_):
            ratings = self.rating_matrix_[nonzero_mask[:, j], j]
            self.item_means_[j] = np.mean(ratings) if len(ratings) > 0 else 0.0

        if self.method == 'user':
            self._compute_user_similarity()
        else:
            self._compute_item_similarity()

        return self

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return np.dot(a, b) / (norm_a * norm_b)

    def _compute_user_similarity(self):
        """Compute pairwise cosine similarity between users (mean-centered)."""
        centered = np.zeros_like(self.rating_matrix_)
        for i in range(self.n_users_):
            mask = self.rating_matrix_[i] > 0
            if self.user_means_[i] > 0:
                centered[i, mask] = self.rating_matrix_[i, mask] - self.user_means_[i]

        self.similarity_matrix_ = np.zeros((self.n_users_, self.n_users_))
        for i in range(self.n_users_):
            for j in range(i + 1, self.n_users_):
                common = (self.rating_matrix_[i] > 0) & (self.rating_matrix_[j] > 0)
                if np.sum(common) > 0:
                    sim = self._cosine_similarity(centered[i, common], centered[j, common])
                    self.similarity_matrix_[i, j] = sim
                    self.similarity_matrix_[j, i] = sim

    def _compute_item_similarity(self):
        """Compute pairwise cosine similarity between items (mean-centered)."""
        centered = np.zeros_like(self.rating_matrix_)
        for j in range(self.n_items_):
            mask = self.rating_matrix_[:, j] > 0
            if self.item_means_[j] > 0:
                centered[mask, j] = self.rating_matrix_[mask, j] - self.item_means_[j]

        self.similarity_matrix_ = np.zeros((self.n_items_, self.n_items_))
        for i in range(self.n_items_):
            for j in range(i + 1, self.n_items_):
                common = (self.rating_matrix_[:, i] > 0) & (self.rating_matrix_[:, j] > 0)
                if np.sum(common) > 0:
                    sim = self._cosine_similarity(centered[common, i], centered[common, j])
                    self.similarity_matrix_[i, j] = sim
                    self.similarity_matrix_[j, i] = sim

    def predict(self, X: np.ndarray = None) -> np.ndarray:
        """
        Predict ratings for all user-item pairs.

        Parameters
        ----------
        X : np.ndarray of shape (n_pairs, 2), optional
            Array of (user_idx, item_idx) pairs to predict.

        Returns
        -------
        np.ndarray of predicted ratings.
        """
        if X is not None:
            return np.array([self._predict_single(int(u), int(i)) for u, i in X])

        predictions = np.zeros_like(self.rating_matrix_)
        unknown = self.rating_matrix_ == 0
        for u in range(self.n_users_):
            for i in range(self.n_items_):
                if unknown[u, i]:
                    predictions[u, i] = self._predict_single(u, i)
                else:
                    predictions[u, i] = self.rating_matrix_[u, i]
        return predictions

    def _predict_single(self, user_idx: int, item_idx: int) -> float:
        """Predict rating for a single user-item pair."""
        if self.method == 'user':
            return self._predict_user_based(user_idx, item_idx)
        return self._predict_item_based(user_idx, item_idx)

    def _predict_user_based(self, user_idx: int, item_idx: int) -> float:
        """Predict using user-based collaborative filtering."""
        ratings = self.rating_matrix_[:, item_idx]
        rated_users = np.where(ratings > 0)[0]

        if len(rated_users) == 0:
            return self.user_means_[user_idx] if self.user_means_[user_idx] > 0 else 3.0

        sims = self.similarity_matrix_[user_idx, rated_users]

        sorted_indices = np.argsort(-np.abs(sims))
        top_k = sorted_indices[:self.k]

        top_sims = sims[top_k]
        top_ratings = ratings[rated_users[top_k]]

        valid = np.abs(top_sims) >= self.min_similarity
        if np.sum(valid) == 0:
            return self.user_means_[user_idx] if self.user_means_[user_idx] > 0 else 3.0

        top_sims = top_sims[valid]
        top_ratings = top_ratings[valid]
        valid_top_indices = top_k[valid]

        deviations = top_ratings - self.user_means_[rated_users[valid_top_indices]]
        weighted_sum = np.sum(top_sims * deviations)
        sim_sum = np.sum(np.abs(top_sims))

        if sim_sum == 0:
            return self.user_means_[user_idx] if self.user_means_[user_idx] > 0 else 3.0

        prediction = self.user_means_[user_idx] + weighted_sum / sim_sum
        return float(np.clip(prediction, 1, 5))

    def _predict_item_based(self, user_idx: int, item_idx: int) -> float:
        """Predict using item-based collaborative filtering."""
        user_ratings = self.rating_matrix_[user_idx, :]
        rated_items = np.where(user_ratings > 0)[0]

        if len(rated_items) == 0:
            return self.item_means_[item_idx] if self.item_means_[item_idx] > 0 else 3.0

        sims = self.similarity_matrix_[item_idx, rated_items]

        sorted_indices = np.argsort(-np.abs(sims))
        top_k = sorted_indices[:self.k]

        top_sims = sims[top_k]
        top_ratings = user_ratings[rated_items[top_k]]

        valid = np.abs(top_sims) >= self.min_similarity
        if np.sum(valid) == 0:
            return self.item_means_[item_idx] if self.item_means_[item_idx] > 0 else 3.0

        top_sims = top_sims[valid]
        top_ratings = top_ratings[valid]
        valid_top_indices = top_k[valid]

        deviations = top_ratings - self.item_means_[rated_items[valid_top_indices]]
        weighted_sum = np.sum(top_sims * deviations)
        sim_sum = np.sum(np.abs(top_sims))

        if sim_sum == 0:
            return self.item_means_[item_idx] if self.item_means_[item_idx] > 0 else 3.0

        prediction = self.item_means_[item_idx] + weighted_sum / sim_sum
        return float(np.clip(prediction, 1, 5))
