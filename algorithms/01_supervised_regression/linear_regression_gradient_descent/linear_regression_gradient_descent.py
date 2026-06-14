"""
Linear Regression (Gradient Descent) — From Scratch
============================================================
Iteratively minimizes MSE using gradient descent.
"""

import numpy as np


class LinearRegressionGD:
    """
    Linear Regression using Gradient Descent optimization.

    Parameters
    ----------
    learning_rate : float, default=0.01
        Step size for each gradient update.
    n_iterations : int, default=1000
        Number of gradient descent steps.
    fit_intercept : bool, default=True
        Whether to learn a bias term.
    verbose : bool, default=False
        Print loss every 100 iterations.

    Attributes
    ----------
    weights_ : np.ndarray — learned weight vector
    loss_history_ : list — MSE at each iteration (for plotting convergence)
    """

    def __init__(self, learning_rate: float = 0.01, n_iterations: int = 1000,
                 fit_intercept: bool = True, verbose: bool = False):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.fit_intercept = fit_intercept
        self.verbose = verbose
        self.weights_ = None
        self.loss_history_ = []

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionGD":
        """
        Train the model using gradient descent.

        Gradient of MSE w.r.t. θ:
            ∇J = (2/n) * X^T (Xθ - y)
        Update rule:
            θ = θ - lr * ∇J
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)

        if self.fit_intercept:
            X = self._add_bias(X)

        n_samples, n_features = X.shape

        # Initialize weights to small random values
        np.random.seed(42)
        self.weights_ = np.random.randn(n_features) * 0.01
        self.loss_history_ = []

        for i in range(self.n_iterations):
            # Forward pass: predictions
            y_pred = X @ self.weights_

            # Compute loss (MSE)
            loss = np.mean((y_pred - y) ** 2)
            self.loss_history_.append(loss)

            # Compute gradient
            gradient = (2 / n_samples) * (X.T @ (y_pred - y))

            # Update weights
            self.weights_ -= self.learning_rate * gradient

            if self.verbose and (i + 1) % 100 == 0:
                print(f"    Iteration {i+1:4d} | Loss: {loss:.6f}")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64)
        if self.fit_intercept:
            X = self._add_bias(X)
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
