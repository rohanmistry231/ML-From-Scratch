"""
Mean Shift Clustering — From Scratch
============================================================
Non-parametric clustering that shifts each point toward the mode
(peak) of the density estimate using a flat kernel (ball of radius
bandwidth). Converges when all points stop moving.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class MeanShift:
    """
    Mean Shift clustering.

    For each point, repeatedly compute the mean of all points within
    bandwidth radius, then shift the point to that mean. Converged
    points that end up close together are merged into the same cluster.

    Parameters
    ----------
    bandwidth : float or None, default=None
        Radius of the kernel window. If None, it is estimated as the
        median of all pairwise distances.
    max_iter : int, default=300
        Maximum number of mean-shift iterations per point.
    tol : float, default=1e-4
        Convergence threshold for mean shift.
    merge_tol : float, default=None
        Distance threshold for merging nearby modes. If None, uses
        bandwidth / 2.
    random_state : int, default=42
        Seed for reproducibility.

    Attributes
    ----------
    cluster_centers_ : np.ndarray of shape (n_clusters, n_features)
        Coordinates of cluster modes.
    labels_ : np.ndarray of shape (n_samples,)
        Cluster labels.
    """

    def __init__(
        self,
        bandwidth: float = None,
        max_iter: int = 300,
        tol: float = 1e-4,
        merge_tol: float = None,
        random_state: int = 42,
    ):
        self.bandwidth = bandwidth
        self.max_iter = max_iter
        self.tol = tol
        self.merge_tol = merge_tol
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None

    def fit(self, X: np.ndarray) -> "MeanShift":
        """
        Fit Mean Shift to the data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training data.

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        n_samples = X.shape[0]

        # Estimate bandwidth if not provided
        if self.bandwidth is None:
            dists = self._pairwise_distances(X)
            self.bandwidth = np.median(dists[dists > 0])

        merge_tol = self.merge_tol if self.merge_tol else self.bandwidth / 2

        # Run mean shift for each point
        shifted = X.copy()
        for i in range(n_samples):
            point = shifted[i]
            for _ in range(self.max_iter):
                # Find all points within bandwidth
                diff = X - point
                dists = np.linalg.norm(diff, axis=1)
                mask = dists <= self.bandwidth

                if not np.any(mask):
                    break

                # Compute mean shift vector
                new_point = X[mask].mean(axis=0)
                shift = np.linalg.norm(new_point - point)

                point = new_point
                if shift < self.tol:
                    break

            shifted[i] = point

        # Merge nearby modes
        unique_centers = []
        for point in shifted:
            merged = False
            for center in unique_centers:
                if np.linalg.norm(point - center) < merge_tol:
                    merged = True
                    break
            if not merged:
                unique_centers.append(point)

        self.cluster_centers_ = np.array(unique_centers)

        # Assign labels by nearest center
        distances = self._pairwise_distances_to_centers(X, self.cluster_centers_)
        self.labels_ = np.argmin(distances, axis=1)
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
        distances = self._pairwise_distances_to_centers(X, self.cluster_centers_)
        return np.argmin(distances, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return cluster labels."""
        self.fit(X)
        return self.labels_

    @staticmethod
    def _pairwise_distances(X: np.ndarray) -> np.ndarray:
        """Compute pairwise Euclidean distance matrix."""
        n = X.shape[0]
        X_norm = np.sum(X ** 2, axis=1, keepdims=True)
        return np.sqrt(np.maximum(X_norm + X_norm.T - 2 * X @ X.T, 0))

    @staticmethod
    def _pairwise_distances_to_centers(
        X: np.ndarray, centers: np.ndarray
    ) -> np.ndarray:
        """Compute distance from each point to each center."""
        X_norm = np.sum(X ** 2, axis=1, keepdims=True)
        C_norm = np.sum(centers ** 2, axis=1, keepdims=True).T
        return np.sqrt(
            np.maximum(X_norm + C_norm - 2 * X @ centers.T, 0)
        )
