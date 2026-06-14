"""
Polynomial Regression — From Scratch
============================================================
Extends linear regression by creating polynomial features (x², x³, etc.)
then fitting a linear model in the expanded feature space.
"""

import numpy as np


class PolynomialRegression:
    """
    Polynomial Regression from scratch.

    Transforms input features into polynomial features up to a given degree,
    then applies the Normal Equation to fit a linear model in the expanded space.

    Parameters
    ----------
    degree : int, default=2
        The degree of the polynomial features.
    fit_intercept : bool, default=True
        Whether to add a bias term.

    Attributes
    ----------
    weights_ : np.ndarray — learned weight vector in the polynomial feature space
    """

    def __init__(self, degree: int = 2, fit_intercept: bool = True):
        self.degree = degree
        self.fit_intercept = fit_intercept
        self.weights_ = None

    def _polynomial_features(self, X: np.ndarray) -> np.ndarray:
        """
        Generate polynomial features up to self.degree.

        For a single feature x, produces: [x, x², x³, ..., x^degree]
        For multiple features, produces all powers of each feature individually.
        (Cross-terms are not included for simplicity.)

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_features * degree)
        """
        n_samples, n_features = X.shape
        features = [X]  # degree 1

        for d in range(2, self.degree + 1):
            features.append(X ** d)

        return np.hstack(features)

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PolynomialRegression":
        """
        Transform features to polynomial space, then solve with Normal Equation.
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)

        if X.ndim == 1:
            X = X.reshape(-1, 1)

        # Transform to polynomial features
        X_poly = self._polynomial_features(X)

        if self.fit_intercept:
            X_poly = self._add_bias(X_poly)

        # Normal Equation
        self.weights_ = np.linalg.pinv(X_poly.T @ X_poly) @ X_poly.T @ y

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        X_poly = self._polynomial_features(X)

        if self.fit_intercept:
            X_poly = self._add_bias(X_poly)

        return X_poly @ self.weights_

    def get_feature_names(self, input_names: list = None) -> list:
        """Return human-readable names for each polynomial feature."""
        if input_names is None:
            input_names = [f"x{i}" for i in range(len(self.weights_) // self.degree)]
        names = []
        if self.fit_intercept:
            names.append("1 (bias)")
        for d in range(1, self.degree + 1):
            for name in input_names:
                names.append(f"{name}^{d}" if d > 1 else name)
        return names
