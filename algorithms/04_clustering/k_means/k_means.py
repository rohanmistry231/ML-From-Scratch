"""
K-Means Clustering — From Scratch
============================================================
Partitions n points into k clusters by minimizing within-cluster
variance (inertia). Uses Lloyd's algorithm: assignment → update.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class KMeans:
    """
    K-Means clustering using Lloyd's algorithm.

    Assigns each sample to the nearest centroid, then recomputes
    centroids as the mean of assigned points. Repeats until convergence.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters (k).
    max_iter : int, default=300
        Maximum number of iterations.
    tol : float, default=1e-4
        Convergence tolerance — if centroids move less than tol, stop.
    random_state : int, default=42
        Seed for reproducibility.

    Attributes
    ----------
    centroids_ : np.ndarray of shape (n_clusters, n_features)
        Final cluster centers.
    labels_ : np.ndarray of shape (n_samples,)
        Cluster label for each training sample.
    inertia_ : float
        Sum of squared distances to nearest centroid.
    n_iter_ : int
        Number of iterations run.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0

    def fit(self, X: np.ndarray) -> "KMeans":
        """
        Fit K-Means to the data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training data.

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        n_samples, n_features = X.shape
        rng = np.random.RandomState(self.random_state)

        # Initialize centroids by picking random samples
        idx = rng.choice(n_samples, self.n_clusters, replace=False)
        centroids = X[idx].copy()

        for i in range(self.max_iter):
            # Assignment step: assign each point to nearest centroid
            distances = self._pairwise_distances(X, centroids)
            labels = np.argmin(distances, axis=1)

            # Update step: recompute centroids
            new_centroids = np.zeros_like(centroids)
            for k in range(self.n_clusters):
                mask = labels == k
                if np.any(mask):
                    new_centroids[k] = X[mask].mean(axis=0)
                else:
                    new_centroids[k] = centroids[k]

            # Check convergence
            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids
            self.n_iter_ = i + 1

            if shift < self.tol:
                break

        self.centroids_ = centroids
        distances = self._pairwise_distances(X, self.centroids_)
        self.labels_ = np.argmin(distances, axis=1)
        self.inertia_ = np.sum(np.min(distances, axis=1))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
            Cluster indices.
        """
        X = np.array(X, dtype=np.float64)
        distances = self._pairwise_distances(X, self.centroids_)
        return np.argmin(distances, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit and return cluster labels in one call.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        self.fit(X)
        return self.labels_

    @staticmethod
    def _pairwise_distances(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        """
        Compute Euclidean distance from each point to each centroid.

        Uses (a-b)^2 = a^2 + b^2 - 2ab for vectorized computation.
        """
        X_norm = np.sum(X ** 2, axis=1, keepdims=True)
        C_norm = np.sum(centroids ** 2, axis=1, keepdims=True).T
        return np.sqrt(np.maximum(X_norm + C_norm - 2 * X @ centroids.T, 0))
