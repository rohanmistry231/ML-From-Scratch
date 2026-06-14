"""
Decision Tree Regressor (CART) — From Scratch
================================================
Binary recursive partitioning using MSE reduction for regression.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class DecisionTreeRegressorNode:
    """A single node in the regression decision tree."""
    def __init__(self):
        self.feature_idx = None
        self.threshold = None
        self.left = None
        self.right = None
        self.value = None  # mean target value (leaf nodes)


class DecisionTreeRegressor:
    """
    CART Decision Tree for regression.

    Uses Mean Squared Error (MSE) reduction to find the best binary
    split at each node.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum depth of the tree. If None, grows until pure or
        min_samples_split is reached.
    min_samples_split : int, default=2
        Minimum number of samples required to split an internal node.
    min_impurity_decrease : float, default=0.0
        Minimum decrease in MSE for a split to be considered.

    Attributes
    ----------
    tree_ : DecisionTreeRegressorNode
        Root node of the fitted tree.
    """

    def __init__(
        self,
        max_depth: int = None,
        min_samples_split: int = 2,
        min_impurity_decrease: float = 0.0,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_impurity_decrease = min_impurity_decrease
        self.tree_ = None

    def _mse(self, y: np.ndarray) -> float:
        """Compute Mean Squared Error of an array (variance)."""
        if len(y) == 0:
            return 0.0
        return np.var(y) * len(y)  # sum of squared errors

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> tuple:
        """
        Find the best feature and threshold to split on.

        Returns (feature_idx, threshold, mse_reduction) or (None, None, 0)
        if no split improves MSE.
        """
        n_samples, n_features = X.shape
        if n_samples < self.min_samples_split:
            return None, None, 0

        parent_mse = self._mse(y)
        best_mse_reduction = -np.inf
        best_feature = None
        best_threshold = None

        for feature_idx in range(n_features):
            thresholds = np.unique(X[:, feature_idx])
            if len(thresholds) <= 1:
                continue

            sorted_vals = np.sort(thresholds)
            midpoints = (sorted_vals[:-1] + sorted_vals[1:]) / 2

            for threshold in midpoints:
                left_mask = X[:, feature_idx] <= threshold
                right_mask = ~left_mask

                if np.sum(left_mask) < 1 or np.sum(right_mask) < 1:
                    continue

                left_mse = self._mse(y[left_mask])
                right_mse = self._mse(y[right_mask])

                mse_reduction = parent_mse - (left_mse + right_mse)

                if mse_reduction > best_mse_reduction:
                    best_mse_reduction = mse_reduction
                    best_feature = feature_idx
                    best_threshold = threshold

        if best_mse_reduction < self.min_impurity_decrease:
            return None, None, 0

        return best_feature, best_threshold, best_mse_reduction

    def _grow_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> DecisionTreeRegressorNode:
        """Recursively grow the regression tree."""
        node = DecisionTreeRegressorNode()

        if self.max_depth is not None and depth >= self.max_depth:
            node.value = np.mean(y)
            return node

        if len(np.unique(y)) == 1:
            node.value = y[0]
            return node

        if len(y) < self.min_samples_split:
            node.value = np.mean(y)
            return node

        feature_idx, threshold, mse_reduction = self._best_split(X, y)

        if feature_idx is None:
            node.value = np.mean(y)
            return node

        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask

        node.feature_idx = feature_idx
        node.threshold = threshold
        node.left = self._grow_tree(X[left_mask], y[left_mask], depth + 1)
        node.right = self._grow_tree(X[right_mask], y[right_mask], depth + 1)

        return node

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeRegressor":
        """
        Build a decision tree regressor from training data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64).ravel()

        self.tree_ = self._grow_tree(X, y, depth=0)

        return self

    def _traverse(self, x: np.ndarray, node: DecisionTreeRegressorNode) -> float:
        """Traverse the tree for a single sample."""
        if node.value is not None:
            return node.value

        if x[node.feature_idx] <= node.threshold:
            return self._traverse(x, node.left)
        else:
            return self._traverse(x, node.right)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict regression target for samples in X.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        X = np.array(X, dtype=np.float64)
        return np.array([self._traverse(x, self.tree_) for x in X])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Return R² score on test data and labels.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        float
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
