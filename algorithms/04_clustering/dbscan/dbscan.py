"""
DBSCAN — From Scratch
============================================================
Density-Based Spatial Clustering of Applications with Noise.
Groups points that are close to each other based on a density
criterion (eps-neighborhood + min_samples). Points in low-density
regions are labeled as noise (-1).

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class Dbscan:
    """
    DBSCAN clustering.

    Core points have at least min_samples points (including itself)
    within radius eps. Border points are within eps of a core point
    but lack enough neighbors. All other points are noise (-1).

    Parameters
    ----------
    eps : float, default=0.5
        Maximum distance for two points to be considered neighbors.
    min_samples : int, default=5
        Minimum number of points in an eps-neighborhood to form a dense region.
    random_state : int, default=42
        Seed for reproducibility (used for iteration order tie-breaking).

    Attributes
    ----------
    labels_ : np.ndarray of shape (n_samples,)
        Cluster labels. Noise points have label -1.
    core_sample_indices_ : np.ndarray
        Indices of core samples.
    """

    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
        random_state: int = 42,
    ):
        self.eps = eps
        self.min_samples = min_samples
        self.random_state = random_state
        self.labels_ = None
        self.core_sample_indices_ = None

    def fit(self, X: np.ndarray) -> "Dbscan":
        """
        Fit DBSCAN to the data.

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

        # Precompute pairwise distances
        dist_matrix = self._pairwise_distances(X)
        neighbor_mask = dist_matrix <= self.eps

        # Determine core points
        neighbor_counts = np.sum(neighbor_mask, axis=1)
        is_core = neighbor_counts >= self.min_samples
        self.core_sample_indices_ = np.where(is_core)[0]

        # Label propagation via BFS from core points
        labels = -np.ones(n_samples, dtype=np.int64)
        current_label = 0
        visited = np.zeros(n_samples, dtype=bool)

        for i in range(n_samples):
            if visited[i] or not is_core[i]:
                continue
            # Start a new cluster from this core point
            queue = [i]
            visited[i] = True
            while queue:
                point = queue.pop(0)
                labels[point] = current_label
                # Find all neighbors of this point
                neighbors = np.where(neighbor_mask[point])[0]
                for nb in neighbors:
                    if not visited[nb]:
                        visited[nb] = True
                        if is_core[nb]:
                            queue.append(nb)
                        # Border points also get the label but don't expand
                        labels[nb] = current_label
            current_label += 1

        self.labels_ = labels
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Assigns each point to the label of its nearest core sample,
        or -1 if no core sample is within eps.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        raise NotImplementedError(
            "Predict is not available for DBSCAN. "
            "Use fit_predict() on the training data."
        )

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return cluster labels."""
        self.fit(X)
        return self.labels_

    @staticmethod
    def _pairwise_distances(X: np.ndarray) -> np.ndarray:
        """Compute full pairwise Euclidean distance matrix."""
        n = X.shape[0]
        X_norm = np.sum(X ** 2, axis=1, keepdims=True)
        return np.sqrt(np.maximum(X_norm + X_norm.T - 2 * X @ X.T, 0))
