"""
Kernel SVM — From Scratch
===========================
Support Vector Machine with RBF / polynomial kernel.
Uses the dual formulation with a simplified gradient-based approach.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


def rbf_kernel(X1: np.ndarray, X2: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """
    RBF (Radial Basis Function) kernel.

    K(x, z) = exp(-gamma * ||x - z||²)
    """
    dists = np.sum(X1 ** 2, axis=1, keepdims=True) + np.sum(X2 ** 2, axis=1) - 2 * X1 @ X2.T
    dists = np.maximum(dists, 0)
    return np.exp(-gamma * dists)


def poly_kernel(X1: np.ndarray, X2: np.ndarray, degree: int = 3, coef0: float = 1.0) -> np.ndarray:
    """
    Polynomial kernel.

    K(x, z) = (x · z + coef0) ^ degree
    """
    return (X1 @ X2.T + coef0) ** degree


class KernelSVM:
    """
    Support Vector Machine with kernel trick.

    Uses a simplified gradient descent on the dual objective to find
    support vectors, then predicts using the kernel expansion.

    Parameters
    ----------
    C : float, default=1.0
        Regularization strength.
    kernel : str, default='rbf'
        Kernel type: 'rbf' or 'poly'.
    gamma : float, default=1.0
        RBF kernel parameter (1 / (2σ²)).
    degree : int, default=3
        Polynomial kernel degree.
    coef0 : float, default=1.0
        Polynomial kernel constant term.
    learning_rate : float, default=0.01
        Step size for dual variable updates.
    n_iter : int, default=1000
        Number of training iterations.

    Attributes
    ----------
    alphas_ : np.ndarray of shape (n_samples,)
        Dual coefficients for each training sample.
    X_train_ : np.ndarray of shape (n_samples, n_features)
        Stored training data for prediction.
    y_train_ : np.ndarray of shape (n_samples,)
        Stored training labels in {-1, +1}.
    b_ : float
        Bias term computed from support vectors.
    support_vectors_ : np.ndarray
        Training samples with alpha > 0.
    """

    def __init__(
        self,
        C: float = 1.0,
        kernel: str = "rbf",
        gamma: float = 1.0,
        degree: int = 3,
        coef0: float = 1.0,
        learning_rate: float = 0.01,
        n_iter: int = 1000,
    ):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.alphas_ = None
        self.X_train_ = None
        self.y_train_ = None
        self.b_ = 0.0
        self.support_vectors_ = None

    def _kernel_matrix(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """Compute the kernel matrix between two sets of points."""
        if self.kernel == "rbf":
            return rbf_kernel(X1, X2, self.gamma)
        elif self.kernel == "poly":
            return poly_kernel(X1, X2, self.degree, self.coef0)
        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KernelSVM":
        """
        Fit kernel SVM using gradient descent on the dual.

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
        self.y_train_ = np.where(y == 0, -1, 1)
        self.X_train_ = X
        n_samples = X.shape[0]

        # Initialize dual variables
        np.random.seed(42)
        self.alphas_ = np.random.uniform(0, self.C / n_samples, n_samples)

        # Precompute kernel matrix
        K = self._kernel_matrix(X, X)

        for _ in range(self.n_iter):
            # Compute predictions
            preds = K @ (self.alphas_ * self.y_train_)

            # Gradient of the dual objective (negated for gradient ascent)
            gradient = 1 - self.y_train_ * preds

            # Projected gradient ascent (clamp alphas to [0, C])
            self.alphas_ += self.learning_rate * gradient
            self.alphas_ = np.clip(self.alphas_, 0, self.C)

        # Compute bias
        sv_mask = self.alphas_ > 1e-6
        if sv_mask.any():
            sv_idx = np.where(sv_mask)[0][0]
            self.b_ = self.y_train_[sv_idx] - np.sum(
                self.alphas_[sv_mask] * self.y_train_[sv_mask] * K[sv_idx][sv_mask]
            )

        self.support_vectors_ = X[sv_mask]

        return self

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
        K = self._kernel_matrix(X, self.X_train_)
        return K @ (self.alphas_ * self.y_train_) + self.b_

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
        decision = self.decision_function(X)
        return np.where(decision >= 0, 1, 0)
