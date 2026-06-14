"""
Multinomial Naive Bayes — From Scratch
=========================================
Probabilistic classifier for discrete count data using Bayes theorem.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class MultinomialNaiveBayes:
    """
    Multinomial Naive Bayes classifier.

    Designed for discrete count features (e.g., word counts in text
    classification). Uses Laplace (add-alpha) smoothing to handle
    zero-frequency problems.

    Parameters
    ----------
    alpha : float, default=1.0
        Additive (Laplace) smoothing parameter. 1.0 gives Laplace
        smoothing; < 1.0 gives Lidstone smoothing.

    Attributes
    ----------
    classes_ : np.ndarray of shape (n_classes,)
        Unique class labels seen during training.
    class_log_prior_ : np.ndarray of shape (n_classes,)
        Log-probability of each class.
    feature_log_prob_ : np.ndarray of shape (n_classes, n_features)
        Log-probability of each feature given each class.
    n_features_ : int
        Number of features.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.classes_ = None
        self.class_log_prior_ = None
        self.feature_log_prob_ = None
        self.n_features_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultinomialNaiveBayes":
        """
        Compute feature log-probabilities using smoothed MLE.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features) — integer counts
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64).ravel()

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        self.n_features_ = X.shape[1]

        self.class_log_prior_ = np.zeros(n_classes)
        self.feature_log_prob_ = np.zeros((n_classes, self.n_features_))

        for i, cls in enumerate(self.classes_):
            X_c = X[y == cls]
            # Class prior: log(count(c) / n)
            self.class_log_prior_[i] = np.log(len(X_c) / len(X))

            # Feature counts with Laplace smoothing
            feature_count = np.sum(X_c, axis=0) + self.alpha
            total_count = np.sum(feature_count)
            self.feature_log_prob_[i, :] = np.log(feature_count / total_count)

        return self

    def predict_log_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Compute log-probabilities for each class.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
        """
        X = np.array(X, dtype=np.float64)
        # log P(class | X) = log P(class) + sum(X * log P(feature | class))
        return self.class_log_prior_ + X @ self.feature_log_prob_.T

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
        """
        log_probs = self.predict_log_proba(X)
        log_probs -= np.max(log_probs, axis=1, keepdims=True)
        probs = np.exp(log_probs)
        return probs / np.sum(probs, axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        log_probs = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_probs, axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return mean accuracy on test data and labels."""
        return np.mean(self.predict(X) == y)
