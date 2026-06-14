"""
Gradient Boosting — From Scratch
=================================
Pure Python + NumPy implementation. Supports regression (MSE loss)
and binary classification (log-loss). Fits an additive ensemble of
shallow regression trees to the negative gradients of the loss.
"""

import numpy as np
from collections import Counter


class RegressionTree:
    """A simple regression tree that stores mean values at leaves."""

    def __init__(self, max_depth: int = 3, min_samples_split: int = 2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegressionTree":
        self.tree_ = self._grow_tree(np.array(X, dtype=np.float64),
                                     np.array(y, dtype=np.float64), depth=0)
        return self

    def _grow_tree(self, X, y, depth):
        n = X.shape[0]
        if depth >= self.max_depth or n < self.min_samples_split or np.var(y) < 1e-7:
            return np.mean(y)

        best_feat, best_thresh = self._best_split(X, y)
        if best_feat is None:
            return np.mean(y)

        left = X[:, best_feat] <= best_thresh
        right = ~left
        if np.sum(left) == 0 or np.sum(right) == 0:
            return np.mean(y)

        return (best_feat, best_thresh,
                self._grow_tree(X[left], y[left], depth + 1),
                self._grow_tree(X[right], y[right], depth + 1))

    def _best_split(self, X, y):
        best_mse = float("inf")
        best_feat, best_thresh = None, None
        parent_mse = np.mean((y - np.mean(y)) ** 2)

        for f in range(X.shape[1]):
            thresholds = np.unique(X[:, f])
            for t in thresholds:
                left = X[:, f] <= t
                right = ~left
                if np.sum(left) < 1 or np.sum(right) < 1:
                    continue
                mse = (np.sum(left) * np.var(y[left]) +
                       np.sum(right) * np.var(y[right])) / len(y)
                if mse < best_mse:
                    best_mse = mse
                    best_feat = f
                    best_thresh = t

        gain = parent_mse - best_mse
        return (best_feat, best_thresh) if gain > 1e-7 else (None, None)

    def predict(self, X):
        X = np.array(X, dtype=np.float64)
        return np.array([self._traverse(x, self.tree_) for x in X])

    def _traverse(self, x, node):
        if not isinstance(node, tuple):
            return node
        feat, thresh, left, right = node
        if x[feat] <= thresh:
            return self._traverse(x, left)
        return self._traverse(x, right)


class GradientBoosting:
    """
    Gradient Boosting for regression (MSE) or binary classification (log-loss).

    Builds an additive ensemble of shallow regression trees. Each new tree
    fits the *negative gradient* of the loss function w.r.t. the current
    prediction, scaled by a learning rate.

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting stages.
    learning_rate : float, default=0.1
        Step-size shrinkage (prevents overfitting).
    max_depth : int, default=3
        Maximum depth of each regression tree.
    min_samples_split : int, default=2
        Minimum samples to split an internal node.

    Attributes
    ----------
    estimators_ : list of RegressionTree
        The fitted trees (one per stage).
    init_pred_ : float
        Initial constant prediction.
    is_classifier_ : bool
        Whether this is a classification task.
    """
    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 max_depth: int = 3, min_samples_split: int = 2):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.estimators_ = []
        self.init_pred_ = 0.0
        self.is_classifier_ = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoosting":
        np.random.seed(42)
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)

        self.is_classifier_ = len(np.unique(y)) == 2

        if self.is_classifier_:
            y = np.where(y == 1, 1.0, 0.0)
            self.init_pred_ = np.clip(np.mean(y), 1e-7, 1 - 1e-7)
            self.init_pred_ = np.log(self.init_pred_ / (1.0 - self.init_pred_))
        else:
            self.init_pred_ = np.mean(y)

        current_pred = np.full(y.shape[0], self.init_pred_)
        self.estimators_ = []

        for _ in range(self.n_estimators):
            if self.is_classifier_:
                proba = 1.0 / (1.0 + np.exp(-current_pred))
                residuals = y - proba
            else:
                residuals = y - current_pred

            tree = RegressionTree(max_depth=self.max_depth,
                                  min_samples_split=self.min_samples_split)
            tree.fit(X, residuals)
            update = tree.predict(X)

            current_pred += self.learning_rate * update
            self.estimators_.append(tree)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64)
        pred = np.full(X.shape[0], self.init_pred_)

        for tree in self.estimators_:
            pred += self.learning_rate * tree.predict(X)

        if self.is_classifier_:
            proba = 1.0 / (1.0 + np.exp(-pred))
            return np.where(proba >= 0.5, 1, 0)
        else:
            return pred

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_classifier_:
            raise AttributeError("predict_proba only for classification.")
        X = np.array(X, dtype=np.float64)
        pred = np.full(X.shape[0], self.init_pred_)
        for tree in self.estimators_:
            pred += self.learning_rate * tree.predict(X)
        proba = 1.0 / (1.0 + np.exp(-pred))
        return np.column_stack([1.0 - proba, proba])
