"""
Gaussian Naive Bayes — From Scratch
=====================================
Probabilistic classifier using Bayes theorem with Gaussian likelihood.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class GaussianNaiveBayes:
    """
    Gaussian Naive Bayes classifier.

    Assumes features are normally distributed within each class. Uses
    maximum likelihood estimates for mean and variance per class/feature.

    Parameters
    ----------
    var_smoothing : float, default=1e-9
        Small constant added to variances to prevent division by zero.

    Attributes
    ----------
    classes_ : np.ndarray of shape (n_classes,)
        Unique class labels seen during training.
    class_prior_ : np.ndarray of shape (n_classes,)
        Log of class priors.
    theta_ : np.ndarray of shape (n_classes, n_features)
        Mean of each feature per class.
    var_ : np.ndarray of shape (n_classes, n_features)
        Variance of each feature per class.
    """

    def __init__(self, var_smoothing: float = 1e-9):
        self.var_smoothing = var_smoothing
        self.classes_ = None
        self.class_prior_ = None
        self.theta_ = None
        self.var_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        """
        Compute Gaussian parameters (mean, variance) for each class.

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

        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]

        self.theta_ = np.zeros((n_classes, n_features))
        self.var_ = np.zeros((n_classes, n_features))
        self.class_prior_ = np.zeros(n_classes)

        for i, cls in enumerate(self.classes_):
            X_c = X[y == cls]
            self.class_prior_[i] = np.log(len(X_c) / len(X))
            self.theta_[i, :] = np.mean(X_c, axis=0)
            self.var_[i, :] = np.var(X_c, axis=0) + self.var_smoothing

        return self

    def _gaussian_pdf(self, X: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
        """
        Compute log of Gaussian PDF for each sample.

        log(p(x)) = -0.5 * [log(2πσ²) + (x - μ)²/σ²]
        """
        return -0.5 * (np.log(2 * np.pi * var) + (X - mean) ** 2 / var)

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
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

        log_probs = np.zeros((n_samples, n_classes))
        for i in range(n_classes):
            class_log_likelihood = np.sum(
                self._gaussian_pdf(X, self.theta_[i], self.var_[i]),
                axis=1,
            )
            log_probs[:, i] = self.class_prior_[i] + class_log_likelihood

        return log_probs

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
        # Normalize log-probs to get probabilities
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
