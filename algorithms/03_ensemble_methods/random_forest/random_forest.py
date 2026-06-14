"""
Random Forest — From Scratch
=============================
Pure Python + NumPy implementation. Extends bagging by
randomly subsampling features at each decision-tree split.
Supports both classification and regression.
"""

import numpy as np
from collections import Counter


class DecisionTree:
    """Decision tree with per-split feature subsampling (for Random Forest)."""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 2,
                 max_features: str = "sqrt"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.tree_ = None
        self.n_features_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTree":
        self.n_features_ = X.shape[1]
        self.tree_ = self._grow_tree(X, y, depth=0)
        return self

    def _get_n_subsample(self) -> int:
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(self.n_features_)))
        elif self.max_features == "log2":
            return max(1, int(np.log2(self.n_features_)) + 1)
        elif isinstance(self.max_features, int):
            return min(self.max_features, self.n_features_)
        else:
            return self.n_features_

    def _grow_tree(self, X: np.ndarray, y: np.ndarray, depth: int):
        n_samples, _ = X.shape
        n_labels = len(np.unique(y))

        if depth >= self.max_depth or n_labels == 1 or n_samples < self.min_samples_split:
            return self._leaf_value(y)

        feat_subset_size = self._get_n_subsample()
        feat_idxs = np.random.choice(self.n_features_, feat_subset_size, replace=False)

        best_feat, best_thresh = self._best_split(X, y, feat_idxs)

        if best_feat is None:
            return self._leaf_value(y)

        left_idxs = X[:, best_feat] <= best_thresh
        right_idxs = ~left_idxs

        if np.sum(left_idxs) == 0 or np.sum(right_idxs) == 0:
            return self._leaf_value(y)

        left = self._grow_tree(X[left_idxs], y[left_idxs], depth + 1)
        right = self._grow_tree(X[right_idxs], y[right_idxs], depth + 1)

        return (best_feat, best_thresh, left, right)

    def _best_split(self, X, y, feat_idxs):
        best_gain = -1.0
        split_idx, split_thresh = None, None

        for feat_idx in feat_idxs:
            X_col = X[:, feat_idx]
            thresholds = np.unique(X_col)
            for thresh in thresholds:
                gain = self._information_gain(y, X_col, thresh)
                if gain > best_gain:
                    best_gain = gain
                    split_idx = feat_idx
                    split_thresh = thresh

        return split_idx, split_thresh

    def _information_gain(self, y, X_col, thresh):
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

    def _impurity(self, y):
        if y.dtype in (np.int32, np.int64, int) or len(np.unique(y)) <= 10:
            _, counts = np.unique(y, return_counts=True)
            probs = counts / len(y)
            return 1.0 - np.sum(probs ** 2)
        return np.var(y)

    def _leaf_value(self, y):
        if y.dtype in (np.int32, np.int64, int) or len(np.unique(y)) <= 10:
            return Counter(y).most_common(1)[0][0]
        return np.mean(y)

    def predict(self, X):
        return np.array([self._traverse(x, self.tree_) for x in X])

    def _traverse(self, x, node):
        if not isinstance(node, tuple):
            return node
        feat, thresh, left, right = node
        if x[feat] <= thresh:
            return self._traverse(x, left)
        return self._traverse(x, right)


class RandomForest:
    """
    Random Forest ensemble for classification and regression.

    Trains ``n_estimators`` decision trees on bootstrap samples. At each
    split, only a random subset of ``max_features`` is considered,
    decorrelating the trees and improving generalisation.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees in the forest.
    max_depth : int, default=5
        Maximum depth of each tree.
    min_samples_split : int, default=2
        Minimum samples required to split an internal node.
    max_features : str or int, default="sqrt"
        Number of features to consider at each split:
        ``"sqrt"``, ``"log2"``, or an integer.
    random_state : int, default=42
        Seed for reproducible sampling.

    Attributes
    ----------
    estimators_ : list of DecisionTree
        The fitted trees.
    is_classifier_ : bool
        Whether this is a classification task.
    """
    def __init__(self, n_estimators: int = 100, max_depth: int = 5,
                 min_samples_split: int = 2, max_features: str = "sqrt",
                 random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state
        self.estimators_ = []
        self.is_classifier_ = True

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForest":
        np.random.seed(self.random_state)
        X, y = np.array(X, dtype=np.float64), np.array(y, dtype=np.float64)
        self.is_classifier_ = len(np.unique(y)) <= 10

        if self.is_classifier_:
            y = y.astype(int)

        n = X.shape[0]
        self.estimators_ = []

        for _ in range(self.n_estimators):
            idxs = np.random.choice(n, size=n, replace=True)
            X_boot, y_boot = X[idxs], y[idxs]
            tree = DecisionTree(max_depth=self.max_depth,
                                min_samples_split=self.min_samples_split,
                                max_features=self.max_features)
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

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_classifier_:
            raise AttributeError("predict_proba is only available for classification.")
        X = np.array(X, dtype=np.float64)
        all_preds = np.array([est.predict(X) for est in self.estimators_])
        n_classes = len(np.unique(all_preds))
        probas = np.zeros((X.shape[0], n_classes))
        for i in range(X.shape[0]):
            counts = Counter(all_preds[:, i])
            for c, cnt in counts.items():
                probas[i, c] = cnt / len(self.estimators_)
        return probas
