"""
Perceptron — From Scratch
===========================
Binary linear classifier using the perceptron learning algorithm.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class Perceptron:
    """
    Perceptron binary classifier.

    A linear threshold classifier that updates weights whenever it
    misclassifies a sample. Converges if the data is linearly separable.

    Parameters
    ----------
    learning_rate : float, default=0.01
        Step size for weight updates.
    n_iter : int, default=1000
        Maximum number of passes through the training data (epochs).
    fit_intercept : bool, default=True
        Whether to add a bias column of ones.
    random_state : int or None, default=None
        Seed for reproducible weight initialization.

    Attributes
    ----------
    weights_ : np.ndarray of shape (n_features + 1,) or (n_features,)
        Learned weight vector (includes bias if fit_intercept=True).
    n_iter_ : int
        Number of epochs actually run.
    errors_ : list
        Number of misclassifications in each epoch.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iter: int = 1000,
        fit_intercept: bool = True,
        random_state: int = None,
    ):
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.fit_intercept = fit_intercept
        self.random_state = random_state
        self.weights_ = None
        self.errors_ = []

    def _add_bias(self, X: np.ndarray) -> np.ndarray:
        """Prepend a column of ones for the intercept term."""
        return np.hstack([np.ones((X.shape[0], 1)), X])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Perceptron":
        """
        Fit the perceptron model using the perceptron learning rule.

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

        # Map labels to {-1, 1} for the perceptron update rule
        y_binary = np.where(y == 0, -1, 1)

        if self.fit_intercept:
            X = self._add_bias(X)

        n_samples, n_features = X.shape

        if self.random_state:
            np.random.seed(self.random_state)
        self.weights_ = np.random.randn(n_features) * 0.01
        self.errors_ = []

        for _ in range(self.n_iter):
            errors = 0
            for i in range(n_samples):
                linear = np.dot(X[i], self.weights_)
                prediction = np.sign(linear)
                if prediction == 0:
                    prediction = -1
                if prediction != y_binary[i]:
                    self.weights_ += self.learning_rate * y_binary[i] * X[i]
                    errors += 1
            self.errors_.append(errors)
            if errors == 0:
                break

        self.n_iter_ = len(self.errors_)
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

        linear = X @ self.weights_
        return np.where(linear >= 0, 1, 0)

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
