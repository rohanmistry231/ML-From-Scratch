"""
Linear Regression (Normal Equation) — From Scratch
============================================================
Closed-form solution using the Normal Equation:
    θ = (X^T X)^(-1) X^T y

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class LinearRegressionNormalEquation:
    """
    Linear Regression using the closed-form Normal Equation.

    The model fits a linear relationship y = Xθ by directly computing
    the optimal weights using:  θ = (X^T X)^(-1) X^T y

    This avoids iterative optimization entirely — one matrix operation
    gives the exact solution.

    Parameters
    ----------
    fit_intercept : bool, default=True
        Whether to add a bias/intercept term. If True, a column of ones
        is prepended to X internally.

    Attributes
    ----------
    weights_ : np.ndarray of shape (n_features,) or (n_features + 1,)
        Learned weight vector (includes bias if fit_intercept=True).
    """

    def __init__(self, fit_intercept: bool = True):
        self.fit_intercept = fit_intercept
        self.weights_ = None

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        """Prepend a column of ones for the intercept term."""
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionNormalEquation":
        """
        Compute the optimal weights using the Normal Equation.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)

        if self.fit_intercept:
            X = self._add_bias(X)

        # Normal Equation: θ = (X^T X)^(-1) X^T y
        # Using np.linalg.pinv for numerical stability (handles near-singular matrices)
        self.weights_ = np.linalg.pinv(X.T @ X) @ X.T @ y

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict target values for new data.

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
        """Return the bias term (first weight if fit_intercept=True)."""
        if self.fit_intercept and self.weights_ is not None:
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
