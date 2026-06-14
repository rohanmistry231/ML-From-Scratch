"""
AdaBoost (SAMME) — From Scratch
================================
Pure Python + NumPy implementation of the SAMME algorithm
(Stagewise Additive Modeling using a Multi-class Exponential
loss). Uses decision stumps as weak learners.

Works for both binary and multi-class classification.
"""

import numpy as np


class DecisionStump:
    """A single-level decision stump for SAMME AdaBoost.

    For binary classification (K=2), uses a polarity trick to
    guarantee the two branches predict opposite labels, which
    is critical for AdaBoost's iterative re-weighting to work.
    For multi-class (K>2), enumerates all K^2 class assignments.
    """

    def __init__(self):
        self.feature_idx_ = None
        self.threshold_ = None
        self.left_class_ = None
        self.right_class_ = None

    def fit(self, X: np.ndarray, y: np.ndarray,
            sample_weight: np.ndarray) -> "DecisionStump":
        n_samples, n_features = X.shape
        classes = np.unique(y)
        n_classes = len(classes)
        min_error = float("inf")

        for feat_idx in range(n_features):
            X_col = X[:, feat_idx]
            thresholds = np.unique(X_col)

            for threshold in thresholds:
                left = X_col <= threshold
                right = ~left
                if np.sum(left) == 0 or np.sum(right) == 0:
                    continue

                if n_classes == 2:
                    c1, c2 = classes[0], classes[1]
                    for left_c, right_c in [(c1, c2), (c2, c1)]:
                        preds = np.where(left, left_c, right_c)
                        error = np.sum(sample_weight[preds != y])
                        if error < min_error:
                            min_error = error
                            self.feature_idx_ = feat_idx
                            self.threshold_ = threshold
                            self.left_class_ = left_c
                            self.right_class_ = right_c
                else:
                    # Multi-class mode: try all K^2 assignments
                    for lc in classes:
                        for rc in classes:
                            preds = np.where(left, lc, rc)
                            error = np.sum(sample_weight[preds != y])
                            if error < min_error:
                                min_error = error
                                self.feature_idx_ = feat_idx
                                self.threshold_ = threshold
                                self.left_class_ = lc
                                self.right_class_ = rc

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_col = X[:, self.feature_idx_]
        return np.where(X_col <= self.threshold_, self.left_class_,
                        self.right_class_)


class Adaboost:
    """
    AdaBoost using the SAMME algorithm for (multi-class) classification.

    Sequentially trains weak learners (decision stumps), each focusing
    more on samples mis-classified by the previous learners. The final
    prediction is a weighted vote.

    Parameters
    ----------
    n_estimators : int, default=50
        Number of weak learners to train.

    Attributes
    ----------
    estimators_ : list of DecisionStump
        The fitted weak learners.
    estimator_weights_ : np.ndarray
        Alpha weights for each estimator.
    classes_ : np.ndarray
        Unique class labels seen during training.
    """
    def __init__(self, n_estimators: int = 50):
        self.n_estimators = n_estimators
        self.estimators_ = []
        self.estimator_weights_ = []
        self.classes_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Adaboost":
        np.random.seed(42)
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=int)
        self.classes_ = np.unique(y)
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

        sample_weight = np.ones(n_samples) / n_samples
        self.estimators_ = []
        self.estimator_weights_ = []

        for _ in range(self.n_estimators):
            stump = DecisionStump()
            stump.fit(X, y, sample_weight)
            preds = stump.predict(X)

            err = np.sum(sample_weight[preds != y])
            err = max(err, 1e-10)

            alpha = np.log((1.0 - err) / err) + np.log(n_classes - 1)

            sample_weight *= np.exp(alpha * (preds != y).astype(float))
            sample_weight /= np.sum(sample_weight)

            self.estimators_.append(stump)
            self.estimator_weights_.append(alpha)

        self.estimator_weights_ = np.array(self.estimator_weights_)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64)
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

        votes = np.zeros((n_samples, n_classes), dtype=float)
        for alpha, stump in zip(self.estimator_weights_, self.estimators_):
            preds = stump.predict(X)
            for i in range(n_samples):
                votes[i, np.where(self.classes_ == preds[i])[0][0]] += alpha

        return self.classes_[np.argmax(votes, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64)
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

        votes = np.zeros((n_samples, n_classes), dtype=float)
        for alpha, stump in zip(self.estimator_weights_, self.estimators_):
            preds = stump.predict(X)
            for i in range(n_samples):
                votes[i, np.where(self.classes_ == preds[i])[0][0]] += alpha

        exp_votes = np.exp(votes - np.max(votes, axis=1, keepdims=True))
        return exp_votes / np.sum(exp_votes, axis=1, keepdims=True)
