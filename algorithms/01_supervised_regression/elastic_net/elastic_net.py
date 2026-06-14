"""
Elastic Net Regression — From Scratch
============================================================
Combines L1 (Lasso) and L2 (Ridge) regularization.
    Loss = MSE + α * [l1_ratio * ||θ||₁ + (1 - l1_ratio)/2 * ||θ||²]

Uses Coordinate Descent with a modified soft-thresholding update.
"""

import numpy as np


class ElasticNet:
    """
    Elastic Net regression combining L1 and L2 penalties.

    Gets the best of both worlds:
    - L1 (Lasso) drives irrelevant weights to exactly zero → feature selection
    - L2 (Ridge) handles correlated features and stabilizes the solution

    Parameters
    ----------
    alpha : float, default=1.0
        Overall regularization strength.
    l1_ratio : float, default=0.5
        Mix between L1 and L2. 1.0 = pure Lasso, 0.0 = pure Ridge.
    n_iterations : int, default=1000
        Max coordinate descent iterations.
    tol : float, default=1e-4
        Convergence tolerance.
    fit_intercept : bool, default=True
        Whether to fit an intercept.

    Attributes
    ----------
    weights_ : np.ndarray — learned weight vector
    n_iter_ : int — actual iterations before convergence
    """

    def __init__(self, alpha: float = 1.0, l1_ratio: float = 0.5,
                 n_iterations: int = 1000, tol: float = 1e-4,
                 fit_intercept: bool = True):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.n_iterations = n_iterations
        self.tol = tol
        self.fit_intercept = fit_intercept
        self.weights_ = None
        self.n_iter_ = 0

    def _soft_threshold(self, rho: float, alpha: float) -> float:
        """Soft-thresholding operator: S(ρ, α) = sign(ρ) * max(|ρ| - α, 0)"""
        if rho > alpha:
            return rho - alpha
        elif rho < -alpha:
            return rho + alpha
        else:
            return 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ElasticNet":
        """
        Fit using Coordinate Descent with elastic net penalty.

        For each feature j, the update is:
            θ_j = S(ρ_j, n·α·l1_ratio) / (||X_j||² + n·α·(1-l1_ratio))

        The numerator is the Lasso soft-threshold.
        The denominator adds the Ridge penalty term.
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)
        n_samples, n_features = X.shape

        # Standardize internally
        self._X_mean = np.mean(X, axis=0)
        self._X_std = np.std(X, axis=0)
        self._X_std[self._X_std == 0] = 1.0
        self._y_mean = np.mean(y)

        X_scaled = (X - self._X_mean) / self._X_std
        y_centered = y - self._y_mean

        # Initialize weights
        weights = np.zeros(n_features)

        # Precompute
        col_norms_sq = np.sum(X_scaled ** 2, axis=0)
        l1_penalty = n_samples * self.alpha * self.l1_ratio
        l2_penalty = n_samples * self.alpha * (1 - self.l1_ratio)

        for iteration in range(self.n_iterations):
            weights_old = weights.copy()

            for j in range(n_features):
                # Residual without feature j
                residual = y_centered - X_scaled @ weights + X_scaled[:, j] * weights[j]

                # Correlation of feature j with residual
                rho = X_scaled[:, j] @ residual

                # Elastic Net update: soft threshold / (norm + L2 penalty)
                denominator = col_norms_sq[j] + l2_penalty
                if denominator == 0:
                    weights[j] = 0.0
                else:
                    weights[j] = self._soft_threshold(rho, l1_penalty) / denominator

            # Check convergence
            if np.max(np.abs(weights - weights_old)) < self.tol:
                self.n_iter_ = iteration + 1
                break
        else:
            self.n_iter_ = self.n_iterations

        # Convert back to original scale
        self.weights_ = weights / self._X_std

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
        return int(np.sum(np.abs(self.weights_) > 1e-10))
