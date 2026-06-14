"""
Bagging (Bootstrap Aggregating) — From Scratch
===============================================
Pure Python + NumPy implementation. Trains an ensemble of
decision trees on bootstrap samples and aggregates via
majority vote (classification) or averaging (regression).
"""

import numpy as np
from collections import Counter


class DecisionTree:
    """Simple decision tree used as base estimator for Bagging."""

    def __init__(self, max_depth: int = 3, min_samples_split: int = 2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTree":
        self.tree_ = self._grow_tree(X, y, depth=0)
        return self

    def _grow_tree(self, X: np.ndarray, y: np.ndarray, depth: int):
        n_samples, n_feats = X.shape
        n_labels = len(np.unique(y))

        if depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split:
            return self._leaf_value(y)

        best_feat, best_thresh = self._best_split(X, y)

        if best_feat is None:
            return self._leaf_value(y)

        left_idxs = X[:, best_feat] <= best_thresh
        right_idxs = ~left_idxs

        if np.sum(left_idxs) == 0 or np.sum(right_idxs) == 0:
            return self._leaf_value(y)

        left = self._grow_tree(X[left_idxs], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs], y[right_idxs], depth + 1)

        return (best_feat, best_thresh, left, right)

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        best_gain = -1.0
        split_idx, split_thresh = None, None

        for feat_idx in range(X.shape[1]):
            X_col = X[:, feat_idx]
            thresholds = np.unique(X_col)
            for thresh in thresholds:
                gain = self._information_gain(y, X_col, thresh)
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_thresh = thresh

        return split_idx, split_thresh

    def _information_gain(self, y: np.ndarray, X_col: np.ndarray, thresh: float) -> float:
        parent_impurity = self._impurity(y)
        left_idxs = X_col <= thresh
        right_idxs = ~left_idxs

        n = len(y)
        n_l, n_r = np.sum(left_idxs), np.sum(right_idxs)
        if n_l == 0 or n_r == 0:
            return 0.0

        e_l = self._impurity(y[left_idxs])
        e_r = self._impurity(y[right_idxs])
        child_impurity = (n_l / n) * e_l + (n_r / n) * e_r

        return parent_impurity - child_impurity

    def _impurity(self, y: np.ndarray) -> float:
        if y.dtype in (np.int32, np.int64, int) or len(np.unique(y)) <= 10:
            _, counts = np.unique(y, return_counts=True)
            probs = counts / len(y)
            return 1.0 - np.sum(probs ** 2)
        return np.var(y)

    def _leaf_value(self, y: np.ndarray):
        if y.dtype in (np.int32, np.int64, int) or len(np.unique(y)) <= 10:
            return Counter(y).most_common(1)[0][0]
        return np.mean(y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._traverse(x, self.tree_) for x in X])

    def _traverse(self, x: np.ndarray, node):
        if not isinstance(node, tuple):
            return node
        feat, thresh, left, right = node
        if x[feat] <= thresh:
            return self._traverse(x, left)
        return self._traverse(x, right)


class Bagging:
    """
    Bootstrap Aggregating (Bagging) ensemble.

    Trains ``n_estimators`` base decision trees, each on a bootstrap
    sample of the training data. Predictions are aggregated via
    majority vote (classification) or averaging (regression).

    Parameters
    ----------
    n_estimators : int, default=10
        Number of base estimators to train.
    max_samples : float, default=1.0
        Fraction of samples to draw for each bootstrap sample.
    max_depth : int, default=3
        Maximum depth of each base decision tree.
    random_state : int, default=42
        Seed for reproducible bootstrap sampling.

    Attributes
    ----------
    estimators_ : list of DecisionTree
        The fitted base estimators.
    is_classifier_ : bool
        Whether the task was classification (inferred from y dtype).
    """
    def __init__(self, n_estimators: int = 10, max_samples: float = 1.0,
                 max_depth: int = 3, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.max_depth = max_depth
        self.random_state = random_state
        self.estimators_ = []
        self.is_classifier_ = True

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Bagging":
        np.random.seed(self.random_state)
        X, y = np.array(X, dtype=np.float64), np.array(y, dtype=np.float64)
        self.is_classifier_ = len(np.unique(y)) <= 10

        if self.is_classifier_:
            y = y.astype(int)

        n = X.shape[0]
        sample_size = max(1, int(self.max_samples * n))
        self.estimators_ = []

        for _ in range(self.n_estimators):
            idxs = np.random.choice(n, size=sample_size, replace=True)
            X_boot, y_boot = X[idxs], y[idxs]
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X_boot, y_boot)
            self.estimators_.append(tree)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64)
        all_preds = np.array([est.predict(X) for est in self.estimators_])

        if self.is_classifier_:
            preds = np.zeros(X.shape[0], dtype=int)
            for i in range(X.shape[0]):
                preds[i] = Counter(all_preds[:, i]).most_common(1)[0][0]
            return preds
        else:
            return np.mean(all_preds, axis=0)
