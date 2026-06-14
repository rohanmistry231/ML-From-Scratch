"""
Stacking (Stacked Generalization) — From Scratch
=================================================
Pure Python + NumPy implementation. Trains multiple base
classifiers/regressors and uses their predictions as features
for a meta-model. Uses K-fold cross-validation to generate
the meta-features, preventing data leakage.
"""

import numpy as np


class Stacking:
    """
    Stacked Generalisation (Stacking) ensemble.

    Fits a list of *base estimators* on the training data, then uses
    their out-of-fold predictions as features to train a *meta estimator*.
    This prevents the meta-model from seeing the same data the base
    models were trained on.

    Parameters
    ----------
    base_estimators : list of objects
        Each must implement ``fit(X, y)`` and ``predict(X)``.
    meta_estimator : object
        Any model with ``fit(X, y)`` and ``predict(X)``.
    n_folds : int, default=5
        Number of cross-validation folds for generating meta-features.

    Attributes
    ----------
    base_estimators_ : list of list
        ``base_estimators_[i][fold]`` — the fitted copy of the i-th base
        estimator on the j-th fold's training portion.
    meta_estimator_ : object
        The fitted meta estimator.
    is_classifier_ : bool
        Whether this is a classification task.
    """
    def __init__(self, base_estimators: list, meta_estimator, n_folds: int = 5):
        self.base_estimators = base_estimators
        self.meta_estimator = meta_estimator
        self.n_folds = n_folds
        self.base_estimators_ = []
        self.meta_estimator_ = None
        self.is_classifier_ = True

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Stacking":
        np.random.seed(42)
        X, y = np.array(X, dtype=np.float64), np.array(y, dtype=np.float64)
        self.is_classifier_ = len(np.unique(y)) <= 10

        if self.is_classifier_:
            y = y.astype(int)

        n = X.shape[0]
        n_base = len(self.base_estimators)
        indices = np.arange(n)
        np.random.shuffle(indices)

        fold_splits = np.array_split(indices, self.n_folds)

        meta_features = np.zeros((n, n_base))
        self.base_estimators_ = [[None for _ in range(self.n_folds)]
                                 for _ in range(n_base)]

        for fold_idx, test_idx in enumerate(fold_splits):
            train_idx = np.setdiff1d(indices, test_idx)
            X_train, y_train = X[train_idx], y[train_idx]
            X_test = X[test_idx]

            for i, base in enumerate(self.base_estimators):
                base_clone = self._clone_estimator(base)
                base_clone.fit(X_train, y_train)
                self.base_estimators_[i][fold_idx] = base_clone
                meta_features[test_idx, i] = base_clone.predict(X_test)

        self.meta_estimator_ = self._clone_estimator(self.meta_estimator)

        if self.is_classifier_:
            meta_features = np.round(meta_features).astype(int)

        self.meta_estimator_.fit(meta_features, y)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64)
        n_base = len(self.base_estimators)
        n_samples = X.shape[0]

        meta_features = np.zeros((n_samples, n_base))
        for i in range(n_base):
            fold_preds = np.zeros((n_samples, self.n_folds))
            for fold_idx in range(self.n_folds):
                fold_preds[:, fold_idx] = self.base_estimators_[i][fold_idx].predict(X)
            meta_features[:, i] = np.mean(fold_preds, axis=1)

        if self.is_classifier_:
            meta_features = np.round(meta_features).astype(int)

        return self.meta_estimator_.predict(meta_features)

    def _clone_estimator(self, estimator):
        import copy
        return copy.deepcopy(estimator)
