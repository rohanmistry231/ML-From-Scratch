"""
Lasso Regression (L1 Regularization) — From Scratch
============================================================
Linear regression with L1 penalty using Coordinate Descent.
    Loss = MSE + α * ||θ||₁

The L1 penalty drives some weights exactly to zero → feature selection.
No closed-form solution exists, so we use coordinate descent.
"""

import numpy as np


class LassoRegression:
    """
    Lasso Regression using Coordinate Descent.

    Minimizes: (1/2n) * ||Xθ - y||² + α * ||θ||₁

    The L1 penalty encourages sparsity — many weights become exactly zero,
    effectively performing automatic feature selection.

    Parameters
    ----------
    alpha : float, default=1.0
        Regularization strength.
    n_iterations : int, default=1000
        Maximum coordinate descent iterations.
    tol : float, default=1e-4
        Convergence tolerance. Stop if max weight change < tol.
    fit_intercept : bool, default=True
        Whether to fit an intercept (not regularized).

    Attributes
    ----------
    weights_ : np.ndarray — learned weight vector
    n_iter_ : int — actual iterations run before convergence
    """

    def __init__(self, alpha: float = 1.0, n_iterations: int = 1000,
                 tol: float = 1e-4, fit_intercept: bool = True):
        self.alpha = alpha
        self.n_iterations = n_iterations
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.weights_ = None
        self.n_iter_ = 0

    def _soft_threshold(self, rho: float, alpha: float) -> float:
        """
        Soft-thresholding operator (proximal operator for L1).

        S(ρ, α) = sign(ρ) * max(|ρ| - α, 0)

        This is the key to why Lasso produces exact zeros:
        if |ρ| < α, the result is exactly 0.
        """
        if rho > alpha:
            return rho - alpha
        elif rho < -alpha:
            return rho + alpha
        else:
            return 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LassoRegression":
        """
        Fit using Coordinate Descent.

        For each feature j, we optimize θ_j while holding all other weights
        fixed. The update uses the soft-thresholding operator.
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)
        n_samples, n_features = X.shape

        # Standardize internally for stable coordinate descent
        self._X_mean = np.mean(X, axis=0)
        self._X_std = np.std(X, axis=0)
        self._X_std[self._X_std == 0] = 1.0
        self._y_mean = np.mean(y)

        X_scaled = (X - self._X_mean) / self._X_std
        y_centered = y - self._y_mean

        # Initialize weights
        weights = np.zeros(n_features)

        # Precompute column norms (they stay constant)
        col_norms_sq = np.sum(X_scaled ** 2, axis=0)

        for iteration in range(self.n_iterations):
            weights_old = weights.copy()

            for j in range(n_features):
                # Compute residual without feature j's contribution
                residual = y_centered - X_scaled @ weights + X_scaled[:, j] * weights[j]

                # Compute rho: correlation of feature j with the residual
                rho = X_scaled[:, j] @ residual

                # Apply soft thresholding
                if col_norms_sq[j] == 0:
                    weights[j] = 0.0
                else:
                    weights[j] = self._soft_threshold(
                        rho, n_samples * self.alpha
                    ) / col_norms_sq[j]

            # Check convergence
            max_change = np.max(np.abs(weights - weights_old))
            if max_change < self.tol:
                self.n_iter_ = iteration + 1
                break
        else:
            self.n_iter_ = self.n_iterations

        # Convert weights back to original scale
        self.weights_ = weights / self._X_std

        # Compute intercept
        if self.fit_intercept:
            self._intercept = self._y_mean - self._X_mean @ self.weights_
        else:
            self._intercept = 0.0

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64)
        return X @ self.weights_ + self._intercept

    @property
    def intercept_(self) -> float:
        return self._intercept

    @property
    def coef_(self) -> np.ndarray:
        return self.weights_

    @property
    def n_nonzero_coefs_(self) -> int:
        """Number of non-zero coefficients (selected features)."""
        return int(np.sum(self.weights_ != 0))
