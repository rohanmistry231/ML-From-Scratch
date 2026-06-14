"""
Ridge Regression (L2 Regularization) — From Scratch
============================================================
Linear regression with an L2 penalty on weights to prevent overfitting.
    Loss = MSE + α * ||θ||²
"""

import numpy as np


class RidgeRegression:
    """
    Ridge Regression (L2 regularized linear regression).

    Adds a penalty term α * ||θ||² to the MSE loss, which shrinks weights
    toward zero and reduces overfitting — especially when features are
    correlated or the model is overparameterized.

    Parameters
    ----------
    alpha : float, default=1.0
        Regularization strength. Larger = stronger penalty = smaller weights.
    fit_intercept : bool, default=True
        Whether to learn a bias term. The bias is NOT regularized.

    Attributes
    ----------
    weights_ : np.ndarray — learned weight vector
    """

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.weights_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        """
        Closed-form solution for Ridge Regression:
            θ = (X^T X + α I)^(-1) X^T y

        The αI term makes the matrix always invertible (even with
        collinear features), which is why Ridge also fixes the
        multicollinearity problem of ordinary least squares.
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)

        if self.fit_intercept:
            X = np.hstack([np.ones((X.shape[0], 1)), X])

        n_features = X.shape[1]

        # Build the regularization matrix
        # Don't regularize the bias term (first element)
        reg_matrix = self.alpha * np.eye(n_features)
        if self.fit_intercept:
            reg_matrix[0, 0] = 0  # no penalty on bias

        # Ridge closed-form: θ = (X^T X + αI)^(-1) X^T y
        self.weights_ = np.linalg.inv(X.T @ X + reg_matrix) @ X.T @ y

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64)
        if self.fit_intercept:
            X = np.hstack([np.ones((X.shape[0], 1)), X])
        return X @ self.weights_

    @property
    def intercept_(self) -> float:
        if self.fit_intercept and self.weights_ is not None:
            return self.weights_[0]
        return 0.0

    @property
    def coef_(self) -> np.ndarray:
        if self.weights_ is None:
            return None
        return self.weights_[1:] if self.fit_intercept else self.weights_
