"""
K-Means++ Clustering — From Scratch
============================================================
Improves K-Means initialization by spreading out initial centroids.
The first centroid is chosen randomly; each subsequent centroid is
chosen with probability proportional to squared distance from the
nearest existing centroid.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class KMeansPlusPlus:
    """
    K-Means clustering with smarter initialization (K-Means++).

    Uses the same Lloyd assignment-update loop as K-Means, but the
    initial centroids are spread out to avoid poor local minima.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters (k).
    max_iter : int, default=300
        Maximum number of iterations.
    tol : float, default=1e-4
        Convergence tolerance.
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

    def _initialize_centroids(self, X: np.ndarray) -> np.ndarray:
        """
        K-Means++ initialization.

        1. Pick first centroid uniformly at random.
        2. For each point, compute D(x) = min distance to nearest centroid.
        3. Pick next centroid with probability D(x)^2 / sum(D(x)^2).
        4. Repeat until k centroids are chosen.
        """
        rng = np.random.RandomState(self.random_state)
        n_samples = X.shape[0]
        centroids = [X[rng.randint(n_samples)]]

        for _ in range(1, self.n_clusters):
            C = np.array(centroids)
            distances = np.min(
                np.sum((X[:, np.newaxis] - C[np.newaxis, :]) ** 2, axis=2),
                axis=1,
            )
            probs = distances / np.sum(distances)
            idx = rng.choice(n_samples, p=probs)
            centroids.append(X[idx])

        return np.array(centroids)

    def fit(self, X: np.ndarray) -> "KMeansPlusPlus":
        """
        Fit K-Means++ to the data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training data.

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        centroids = self._initialize_centroids(X)

        for i in range(self.max_iter):
            distances = self._pairwise_distances(X, centroids)
            labels = np.argmin(distances, axis=1)

            new_centroids = np.zeros_like(centroids)
            for k in range(self.n_clusters):
                mask = labels == k
                if np.any(mask):
                    new_centroids[k] = X[mask].mean(axis=0)
                else:
                    new_centroids[k] = centroids[k]

            shift = np.linalg.norm(new_centroids - centroids)
            centroids = new_centroids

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
        """
        X = np.array(X, dtype=np.float64)
        distances = self._pairwise_distances(X, self.centroids_)
        return np.argmin(distances, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return cluster labels."""
        self.fit(X)
        return self.labels_

    @staticmethod
    def _pairwise_distances(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
        X_norm = np.sum(X ** 2, axis=1, keepdims=True)
        C_norm = np.sum(centroids ** 2, axis=1, keepdims=True).T
        return np.sqrt(np.maximum(X_norm + C_norm - 2 * X @ centroids.T, 0))
