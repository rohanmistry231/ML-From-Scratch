"""
Linear SVM (Hinge Loss + Subgradient Descent) — From Scratch
===============================================================
Linear Support Vector Machine trained via subgradient descent on
the primal hinge-loss objective.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class LinearSVM:
    """
    Linear Support Vector Machine classifier.

    Uses hinge loss with L2 regularization, optimized via subgradient
    descent (SGD). Finds the maximum-margin separating hyperplane.

    Parameters
    ----------
    learning_rate : float, default=0.001
        Step size for gradient descent.
    n_iter : int, default=1000
        Number of passes through the training data.
    C : float, default=1.0
        Regularization strength (inverse of λ). Smaller C = more
        regularization (softer margin).
    fit_intercept : bool, default=True
        Whether to add a bias column of ones.
    random_state : int or None, default=None
        Seed for reproducibility.

    Attributes
    ----------
    weights_ : np.ndarray of shape (n_features + 1,) or (n_features,)
        Learned weight vector (includes bias if fit_intercept=True).
    support_vectors_ : np.ndarray of shape (n_sv, n_features)
        Indices of support vectors (samples with non-zero loss).
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        n_iter: int = 1000,
        C: float = 1.0,
        fit_intercept: bool = True,
        random_state: int = None,
    ):
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.C = C
        self.fit_intercept = fit_intercept
        self.random_state = random_state
        self.weights_ = None
        self.support_vectors_ = None

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        """Prepend a column of ones for the intercept term."""
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearSVM":
        """
        Fit linear SVM using subgradient descent.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,) — labels should be {0, 1}

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64).ravel()

        # Map labels to {-1, +1}
        y_binary = np.where(y == 0, -1, 1)

        if self.fit_intercept:
            X = self._add_bias(X)

        n_samples, n_features = X.shape

        if self.random_state:
            np.random.seed(self.random_state)
        self.weights_ = np.random.randn(n_features) * 0.01

        for _ in range(self.n_iter):
            # Hinge loss gradient (subgradient)
            margins = y_binary * (X @ self.weights_)
            # Samples with margin < 1 contribute to gradient
            mask = margins < 1
            grad = self.weights_.copy()
            if self.fit_intercept:
                grad[0] = 0  # Don't regularize bias
            grad -= self.C * (X[mask] * y_binary[mask].reshape(-1, 1)).sum(axis=0) / n_samples
            self.weights_ -= self.learning_rate * grad

        # Identify support vectors
        margins = y_binary * (X @ self.weights_)
        sv_mask = margins <= 1 + 1e-6
        if self.fit_intercept:
            self.support_vectors_ = X[sv_mask, 1:]
        else:
            self.support_vectors_ = X[sv_mask]

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples in X.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,) — labels 0 or 1
        """
        X = np.array(X, dtype=np.float64)
        if self.fit_intercept:
            X = self._add_bias(X)
        decision = X @ self.weights_
        return np.where(decision >= 0, 1, 0)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Signed distance from the decision boundary.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        X = np.array(X, dtype=np.float64)
        if self.fit_intercept:
            X = self._add_bias(X)
        return X @ self.weights_

    @property
    def intercept_(self) -> float:
        """Return the bias term."""
        if self.weights_ is None:
            return 0.0
        if self.fit_intercept:
            return self.weights_[0]
        return 0.0

    @property
    def coef_(self) -> np.ndarray:
        """Return the feature coefficients (excluding bias)."""
        if self.weights_ is None:
            return None
        if self.fit_intercept:
            return self.weights_[1:]
        return self.weights_
