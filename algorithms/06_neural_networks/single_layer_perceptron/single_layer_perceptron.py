"""
Single-Layer Perceptron (Binary Classifier) — From Scratch
============================================================
A single neuron with sigmoid activation trained via gradient descent.
Equivalent to logistic regression.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np

from utils.activations import sigmoid, sigmoid_derivative
from utils.losses import binary_cross_entropy, binary_cross_entropy_gradient


class SingleLayerPerceptron:
    """
    Single-Layer Perceptron — binary classifier with sigmoid output.

    The model computes:  ŷ = σ(X · w + b)
    where σ is the sigmoid activation, w are weights, b is bias.

    Parameters
    ----------
    learning_rate : float, default=0.01
        Step size for gradient descent updates.
    n_iter : int, default=1000
        Number of passes over the training data.
    fit_intercept : bool, default=True
        Whether to learn a bias term.
    seed : int, default=42
        Random seed for reproducible weight initialization.

    Attributes
    ----------
    weights_ : np.ndarray of shape (n_features,) or (n_features + 1,)
        Learned weight vector (includes bias if fit_intercept=True).
    losses_ : list of float
        Cross-entropy loss after each epoch.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iter: int = 1000,
        fit_intercept: bool = True,
        seed: int = 42,
    ):
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.fit_intercept = fit_intercept
        self.seed = seed
        self.weights_ = None
        self.losses_ = []

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        """Prepend a column of ones for the bias term."""
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def _initialize_weights(self, n_features: int) -> None:
        """Initialize weights with small random values."""
        rng = np.random.RandomState(self.seed)
        bound = 1.0 / np.sqrt(n_features)
        self.weights_ = rng.uniform(-bound, bound, size=n_features)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SingleLayerPerceptron":
        """
        Fit the perceptron using gradient descent.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training feature matrix.
        y : np.ndarray of shape (n_samples,)
            Binary target values (0 or 1).

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64).reshape(-1, 1)

        if self.fit_intercept:
            X = self._add_bias(X)

        n_samples, n_features = X.shape
        self._initialize_weights(n_features)
        self.losses_ = []

        for _ in range(self.n_iter):
            z = X @ self.weights_.reshape(-1, 1)
            y_pred = sigmoid(z)

            loss = binary_cross_entropy(y.flatten(), y_pred.flatten())
            self.losses_.append(loss)

            dz = y_pred - y  # combined BCE + sigmoid gradient: ŷ - y
            dw = (X.T @ dz) / n_samples

            self.weights_ -= self.learning_rate * dw.flatten()

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,) with probabilities in [0, 1]
        """
        X = np.array(X, dtype=np.float64)
        if self.fit_intercept:
            X = self._add_bias(X)
        z = X @ self.weights_.reshape(-1, 1)
        return sigmoid(z).flatten()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predict binary class labels.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        threshold : float, default=0.5
            Decision threshold.

        Returns
        -------
        np.ndarray of shape (n_samples,) with labels in {0, 1}
        """
        return (self.predict_proba(X) >= threshold).astype(int)
