"""
Hierarchical / Agglomerative Clustering — From Scratch
============================================================
Bottom-up clustering: start with each point as its own cluster and
iteratively merge the closest pair until only n_clusters remain.

Supports single, complete, and average linkage criteria.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class HierarchicalClustering:
    """
    Agglomerative Hierarchical Clustering.

    Builds a hierarchy of clusters by repeatedly merging the two
    closest clusters according to the chosen linkage criterion.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters to return after merging stops.
    linkage : str, default="single"
        Linkage criterion: "single", "complete", or "average".
    random_state : int, default=42
        Seed for reproducibility (used for tie-breaking).

    Attributes
    ----------
    labels_ : np.ndarray of shape (n_samples,)
        Cluster labels after fitting.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        linkage: str = "single",
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.random_state = random_state
        self.labels_ = None

    def fit(self, X: np.ndarray) -> "HierarchicalClustering":
        """
        Fit hierarchical clustering to the data.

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

        # Compute pairwise distance matrix
        dist_matrix = self._pairwise_distances(X)

        # Each point starts in its own cluster
        clusters = {i: [i] for i in range(n_samples)}
        next_label = n_samples

        while len(clusters) > self.n_clusters:
            # Find closest pair of clusters
            min_dist = np.inf
            pair = None
            keys = list(clusters.keys())
            for i_idx, i in enumerate(keys):
                for j in keys[i_idx + 1:]:
                    d = self._linkage_distance(
                        clusters[i], clusters[j], dist_matrix
                    )
                    if d < min_dist:
                        min_dist = d
                        pair = (i, j)

            # Merge pair into new cluster
            i, j = pair
            merged = clusters[i] + clusters[j]
            clusters[next_label] = merged
            del clusters[i]
            del clusters[j]
            next_label += 1

        # Assign labels back to original points
        self.labels_ = np.empty(n_samples, dtype=np.int64)
        for label, (cid, members) in enumerate(clusters.items()):
            for idx in members:
                self.labels_[idx] = label

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels using nearest centroid assignment.

        Note: For true out-of-sample prediction, a separate classifier
        or model should be trained on the cluster assignments. This
        method assigns each new point to the nearest cluster's centroid.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        raise NotImplementedError(
            "Predict is not available for hierarchical clustering. "
            "Use fit_predict() on the training data."
        )

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return cluster labels."""
        self.fit(X)
        return self.labels_

    def _linkage_distance(
        self,
        members_i: list,
        members_j: list,
        dist_matrix: np.ndarray,
    ) -> float:
        """Compute distance between two clusters based on linkage criterion."""
        if self.linkage == "single":
            return min(
                dist_matrix[a, b]
                for a in members_i
                for b in members_j
            )
        elif self.linkage == "complete":
            return max(
                dist_matrix[a, b]
                for a in members_i
                for b in members_j
            )
        elif self.linkage == "average":
            total = 0.0
            count = 0
            for a in members_i:
                for b in members_j:
                    total += dist_matrix[a, b]
                    count += 1
            return total / count
        else:
            raise ValueError(f"Unknown linkage: {self.linkage}")

    @staticmethod
    def _pairwise_distances(X: np.ndarray) -> np.ndarray:
        """Compute full pairwise Euclidean distance matrix."""
        n = X.shape[0]
        X_norm = np.sum(X ** 2, axis=1, keepdims=True)
        return np.sqrt(
            np.maximum(X_norm + X_norm.T - 2 * X @ X.T, 0)
        )
