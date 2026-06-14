"""
Matrix Factorization (SVD) — From Scratch
===========================================
Singular Value Decomposition for recommendation.
Learns latent user/item factors using stochastic gradient descent.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class MatrixFactorization:
    """
    Matrix Factorization using SGD for recommendation systems.

    Decomposes the rating matrix R into user factors P and item factors Q
    such that R ≈ P @ Q.T + bias terms.

    Parameters
    ----------
    n_factors : int, default=10
        Number of latent factors.
    learning_rate : float, default=0.01
        Step size for gradient descent.
    reg : float, default=0.1
        L2 regularization strength.
    n_epochs : int, default=100
        Number of training epochs.
    random_state : int, default=42
        Seed for reproducibility.

    Attributes
    ----------
    user_factors_ : np.ndarray of shape (n_users, n_factors)
        Learned user latent factors.
    item_factors_ : np.ndarray of shape (n_items, n_factors)
        Learned item latent factors.
    user_bias_ : np.ndarray of shape (n_users,)
        User bias terms.
    item_bias_ : np.ndarray of shape (n_items,)
        Item bias terms.
    global_bias_ : float
        Global average rating.
    """

    def __init__(self, n_factors: int = 10, learning_rate: float = 0.01,
                 reg: float = 0.1, n_epochs: int = 100, random_state: int = 42):
        self.n_factors = n_factors
        self.lr = learning_rate
        self.reg = reg
        self.n_epochs = n_epochs
        self.random_state = random_state
        self.user_factors_ = None
        self.item_factors_ = None
        self.user_bias_ = None
        self.item_bias_ = None
        self.global_bias_ = 0.0

    def fit(self, X: np.ndarray) -> "MatrixFactorization":
        """
        Factorize the rating matrix using SGD.

        X is a (n_users, n_items) rating matrix where 0 means unknown.

        Parameters
        ----------
        X : np.ndarray of shape (n_users, n_items)
            Rating matrix with known ratings > 0.

        Returns
        -------
        self
        """
        rng = np.random.RandomState(self.random_state)

        R = np.array(X, dtype=np.float64)
        R[np.isnan(R)] = 0.0

        n_users, n_items = R.shape

        users, items = np.where(R > 0)
        ratings = R[users, items]

        self.global_bias_ = float(np.mean(ratings))

        self.user_factors_ = rng.randn(n_users, self.n_factors) * 0.1
        self.item_factors_ = rng.randn(n_items, self.n_factors) * 0.1
        self.user_bias_ = np.zeros(n_users)
        self.item_bias_ = np.zeros(n_items)

        n_ratings = len(users)

        for _ in range(self.n_epochs):
            idx = rng.permutation(n_ratings)
            users_shuffled = users[idx]
            items_shuffled = items[idx]
            ratings_shuffled = ratings[idx]

            for u, i, r in zip(users_shuffled, items_shuffled, ratings_shuffled):
                pred = (self.global_bias_ + self.user_bias_[u] + self.item_bias_[i]
                        + np.dot(self.user_factors_[u], self.item_factors_[i]))
                error = r - pred

                self.user_bias_[u] += self.lr * (error - self.reg * self.user_bias_[u])
                self.item_bias_[i] += self.lr * (error - self.reg * self.item_bias_[i])

                uf = self.user_factors_[u].copy()
                self.user_factors_[u] += self.lr * (
                    error * self.item_factors_[i] - self.reg * self.user_factors_[u]
                )
                self.item_factors_[i] += self.lr * (
                    error * uf - self.reg * self.item_factors_[i]
                )

        return self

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
            preds = []
            for u, i in X:
                u, i = int(u), int(i)
                p = (self.global_bias_ + self.user_bias_[u] + self.item_bias_[i]
                     + np.dot(self.user_factors_[u], self.item_factors_[i]))
                preds.append(float(np.clip(p, 1, 5)))
            return np.array(preds)

        pred_matrix = (self.global_bias_ + self.user_bias_[:, np.newaxis]
                       + self.item_bias_[np.newaxis, :]
                       + self.user_factors_ @ self.item_factors_.T)
        return np.clip(pred_matrix, 1, 5)
