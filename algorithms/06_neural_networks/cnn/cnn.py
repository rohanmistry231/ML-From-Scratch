"""
Convolutional Neural Network (CNN) — From Scratch
====================================================
A simple CNN for image classification with:
  - 2D convolution (single filter)
  - ReLU activation
  - Max pooling
  - Fully-connected output layer

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np

from utils.activations import relu, relu_derivative, softmax
from utils.losses import categorical_cross_entropy


class Conv2D:
    """2D Convolution layer with a single learnable filter."""

    def __init__(self, kernel_size: int = 3, seed: int = 42):
        self.kernel_size = kernel_size
        rng = np.random.RandomState(seed)
        self.kernel = rng.randn(kernel_size, kernel_size) * 0.1
        self.bias = 0.0

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass: convolve input with kernel.

        Parameters
        ----------
        X : np.ndarray of shape (h, w) — single input image

        Returns
        -------
        np.ndarray of shape (h_out, w_out)
        """
        self.X = X
        h, w = X.shape
        k = self.kernel_size
        h_out = h - k + 1
        w_out = w - k + 1
        output = np.zeros((h_out, w_out))
        for i in range(h_out):
            for j in range(w_out):
                output[i, j] = np.sum(X[i:i + k, j:j + k] * self.kernel) + self.bias
        return output

    def backward(self, d_out: np.ndarray, lr: float) -> np.ndarray:
        """
        Backward pass: compute gradients and update kernel.

        Parameters
        ----------
        d_out : np.ndarray of shape (h_out, w_out)
            Gradient from next layer.
        lr : float
            Learning rate.

        Returns
        -------
        np.ndarray of shape (h, w) — gradient to pass backward
        """
        k = self.kernel_size
        h, w = self.X.shape
        d_X = np.zeros_like(self.X)
        d_kernel = np.zeros_like(self.kernel)

        for i in range(d_out.shape[0]):
            for j in range(d_out.shape[1]):
                d_kernel += d_out[i, j] * self.X[i:i + k, j:j + k]
                d_X[i:i + k, j:j + k] += d_out[i, j] * self.kernel

        self.kernel -= lr * d_kernel
        self.bias -= lr * np.sum(d_out)
        return d_X


class MaxPool2D:
    """2D Max Pooling layer with 2x2 pool size and stride 2."""

    def __init__(self, pool_size: int = 2):
        self.pool_size = pool_size

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass: downsample by taking max in each pool window.

        Parameters
        ----------
        X : np.ndarray of shape (h, w)

        Returns
        -------
        np.ndarray of shape (h//2, w//2)
        """
        self.X = X
        h, w = X.shape
        p = self.pool_size
        h_out = h // p
        w_out = w // p
        output = np.zeros((h_out, w_out))
        self.max_mask = np.zeros_like(X)
        for i in range(h_out):
            for j in range(w_out):
                region = X[i * p:(i + 1) * p, j * p:(j + 1) * p]
                max_val = np.max(region)
                output[i, j] = max_val
                mask = (region == max_val)
                self.max_mask[i * p:(i + 1) * p, j * p:(j + 1) * p] = mask * (
                    1.0 / np.sum(mask) if np.sum(mask) > 0 else 0
                )
        return output

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        """
        Backward pass: upsample gradient through pooling mask.

        Parameters
        ----------
        d_out : np.ndarray of shape (h_out, w_out)

        Returns
        -------
        np.ndarray of shape (h, w)
        """
        d_X = np.zeros_like(self.X)
        p = self.pool_size
        for i in range(d_out.shape[0]):
            for j in range(d_out.shape[1]):
                d_X[i * p:(i + 1) * p, j * p:(j + 1) * p] += (
                    d_out[i, j] * self.max_mask[i * p:(i + 1) * p, j * p:(j + 1) * p]
                )
        return d_X


class Flatten:
    """Flatten 2D feature maps to 1D vector."""

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.shape = X.shape
        return X.flatten()

    def backward(self, d_out: np.ndarray) -> np.ndarray:
        return d_out.reshape(self.shape)


class Dense:
    """Fully-connected layer."""

    def __init__(self, n_in: int, n_out: int, seed: int = 42):
        rng = np.random.RandomState(seed)
        bound = np.sqrt(6.0 / (n_in + n_out))
        self.W = rng.uniform(-bound, bound, (n_in, n_out))
        self.b = np.zeros((1, n_out))

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.X = X
        return X @ self.W + self.b.flatten()

    def backward(self, d_out: np.ndarray, lr: float) -> np.ndarray:
        dW = np.outer(self.X, d_out)
        db = d_out
        dX = d_out @ self.W.T
        self.W -= lr * dW
        self.b -= lr * db
        return dX


class Cnn:
    """
    Simple Convolutional Neural Network for image classification.

    Architecture: Conv2D → ReLU → MaxPool2D → Flatten → Dense → Softmax

    Parameters
    ----------
    kernel_size : int, default=3
        Size of the convolution filter.
    learning_rate : float, default=0.01
        Step size for gradient descent.
    n_iter : int, default=500
        Number of training epochs.
    seed : int, default=42
        Random seed for reproducibility.

    Attributes
    ----------
    losses_ : list of float
        Cross-entropy loss after each epoch.
    """

    def __init__(
        self,
        kernel_size: int = 3,
        learning_rate: float = 0.01,
        n_iter: int = 500,
        seed: int = 42,
    ):
        self.kernel_size = kernel_size
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.seed = seed
        self.conv = None
        self.pool = None
        self.flatten = None
        self.fc = None
        self.losses_ = []

    def _build(self, input_shape: tuple, n_classes: int) -> None:
        """Build layer stack based on input dimensions."""
        h, w = input_shape
        self.conv = Conv2D(self.kernel_size, self.seed)
        h_conv = h - self.kernel_size + 1
        w_conv = w - self.kernel_size + 1
        self.pool = MaxPool2D(2)
        h_pool = h_conv // 2
        w_pool = w_conv // 2
        n_flatten = h_pool * w_pool
        self.flatten = Flatten()
        self.fc = Dense(n_flatten, n_classes, self.seed)

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Full forward pass for a single sample."""
        out = self.conv.forward(X)
        out = relu(out)
        out = self.pool.forward(out)
        out = self.flatten.forward(out)
        out = self.fc.forward(out)
        return out

    def backward(self, y_true: int, output: np.ndarray) -> None:
        """Backward pass using cross-entropy + softmax gradient."""
        d_out = output.copy()
        d_out[y_true] -= 1
        d_out = self.fc.backward(d_out, self.learning_rate)
        d_out = self.flatten.backward(d_out)
        d_out = self.pool.backward(d_out)
        d_out = relu_derivative(d_out)
        _ = self.conv.backward(d_out, self.learning_rate)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Cnn":
        """
        Train the CNN using gradient descent.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, h, w)
            Training images.
        y : np.ndarray of shape (n_samples,)
            Class labels (0-indexed integers).

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.int64)
        n_samples = X.shape[0]
        n_classes = len(np.unique(y))
        input_shape = X.shape[1:]
        self._build(input_shape, n_classes)
        self.losses_ = []

        for epoch in range(self.n_iter):
            epoch_loss = 0.0
            for i in range(n_samples):
                output = self.forward(X[i])
                probs = softmax(output)
                y_onehot = np.eye(n_classes)[y[i]]
                epoch_loss += categorical_cross_entropy(
                    y_onehot.reshape(1, -1), probs.reshape(1, -1)
                )
                self.backward(y[i], probs)

            self.losses_.append(epoch_loss / n_samples)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, h, w)

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
        """
        X = np.array(X, dtype=np.float64)
        n_samples = X.shape[0]
        probs_list = []
        for i in range(n_samples):
            output = self.forward(X[i])
            probs_list.append(softmax(output))
        return np.array(probs_list)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, h, w)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        return np.argmax(self.predict_proba(X), axis=1)
