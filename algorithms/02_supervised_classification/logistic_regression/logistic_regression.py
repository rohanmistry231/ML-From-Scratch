"""
Logistic Regression (Binary + Multiclass Softmax) — From Scratch
=================================================================
Binary classification via sigmoid + logistic loss (cross-entropy).
Multiclass via softmax + categorical cross-entropy.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np
from utils.activations import sigmoid, softmax


class LogisticRegression:
    """
    Logistic Regression supporting binary and multiclass classification.

    Binary mode: sigmoid + binary cross-entropy.
    Multiclass mode: softmax + categorical cross-entropy (one-vs-all training).

    Uses batch gradient descent with optional L2 regularization.

    Parameters
    ----------
    learning_rate : float, default=0.01
        Step size for gradient descent.
    n_iter : int, default=1000
        Number of gradient descent iterations.
    reg_strength : float, default=0.0
        L2 regularization strength (0 = no regularization).
    fit_intercept : bool, default=True
        Whether to add a bias column of ones.

    Attributes
    ----------
    weights_ : np.ndarray of shape (n_features,) or (n_features, n_classes)
        Learned weight vector/matrix.
    classes_ : np.ndarray of shape (n_classes,)
        Unique class labels seen during training.
    n_classes_ : int
        Number of classes.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iter: int = 1000,
        reg_strength: float = 0.0,
        fit_intercept: bool = True,
    ):
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.reg_strength = reg_strength
        self.fit_intercept = fit_intercept
        self.weights_ = None
        self.classes_ = None
        self.n_classes_ = None

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        """Prepend a column of ones for the intercept term."""
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        """
        Fit logistic regression model using batch gradient descent.

        Automatically detects binary vs multiclass based on unique labels.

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
        self.n_classes_ = len(self.classes_)

        if self.fit_intercept:
            X = self._add_bias(X)

        n_samples, n_features = X.shape

        if self.n_classes_ == 2:
            # Binary: map labels to {0, 1}
            y_bin = (y == self.classes_[1]).astype(float)
            self.weights_ = np.zeros(n_features)

            for _ in range(self.n_iter):
                linear = X @ self.weights_
                preds = sigmoid(linear)
                error = preds - y_bin
                grad = (X.T @ error) / n_samples
                if self.reg_strength > 0:
                    grad += self.reg_strength * self.weights_
                    grad[0] -= self.reg_strength * self.weights_[0]
                self.weights_ -= self.learning_rate * grad
        else:
            # Multiclass: one-vs-all with softmax
            self.weights_ = np.zeros((n_features, self.n_classes_))
            y_onehot = np.zeros((n_samples, self.n_classes_))
            for i, cls in enumerate(self.classes_):
                y_onehot[:, i] = (y == cls).astype(float)

            for _ in range(self.n_iter):
                logits = X @ self.weights_
                probs = softmax(logits)
                error = probs - y_onehot
                grad = (X.T @ error) / n_samples
                if self.reg_strength > 0:
                    grad[:-1, :] += self.reg_strength * self.weights_[:-1, :]
                self.weights_ -= self.learning_rate * grad

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,) for binary or (n_samples, n_classes)
        """
        X = np.array(X, dtype=np.float64)
        if self.fit_intercept:
            X = self._add_bias(X)

        if self.n_classes_ == 2:
            probs = sigmoid(X @ self.weights_)
            return np.vstack([1 - probs, probs]).T
        else:
            logits = X @ self.weights_
            return softmax(logits)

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
        proba = self.predict_proba(X)
        if self.n_classes_ == 2:
            return np.where(proba[:, 1] >= 0.5, self.classes_[1], self.classes_[0])
        else:
            return self.classes_[np.argmax(proba, axis=1)]

    @property
    def intercept_(self) -> np.ndarray:
        """Return the bias term(s)."""
        if self.weights_ is None:
            return None
        if self.fit_intercept:
            if self.n_classes_ == 2:
                return self.weights_[0]
            return self.weights_[0, :]
        return np.zeros(self.n_classes_ or 1)

    @property
    def coef_(self) -> np.ndarray:
        """Return the feature coefficients (excluding bias)."""
        if self.weights_ is None:
            return None
        if self.fit_intercept:
            if self.n_classes_ == 2:
                return self.weights_[1:]
            return self.weights_[1:, :]
        return self.weights_
