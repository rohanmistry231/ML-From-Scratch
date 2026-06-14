"""
Multi-Layer Perceptron (Backpropagation) — From Scratch
=========================================================
A fully-connected feedforward neural network with configurable
hidden layers, trained via backpropagation and gradient descent.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np

from utils.activations import sigmoid, sigmoid_derivative, relu, relu_derivative
from utils.losses import mse_loss, mse_gradient, binary_cross_entropy


class MultiLayerPerceptron:
    """
    Multi-Layer Perceptron with backpropagation.

    Supports arbitrary hidden layer sizes with ReLU or sigmoid
    activations. Output layer uses linear activation for regression
    or sigmoid for binary classification.

    Parameters
    ----------
    hidden_layer_sizes : tuple of int, default=(64, 32)
        Number of neurons in each hidden layer.
    learning_rate : float, default=0.01
        Step size for gradient descent.
    n_iter : int, default=1000
        Number of training epochs.
    activation : str, default='relu'
        Hidden layer activation: 'relu' or 'sigmoid'.
    output_activation : str, default='sigmoid'
        Output activation: 'sigmoid' or 'linear'.
    seed : int, default=42
        Random seed for reproducibility.

    Attributes
    ----------
    weights_ : list of np.ndarray
        Weight matrices for each layer.
    biases_ : list of np.ndarray
        Bias vectors for each layer.
    losses_ : list of float
        Training loss after each epoch.
    """

    def __init__(
        self,
        hidden_layer_sizes: tuple = (64, 32),
        learning_rate: float = 0.01,
        n_iter: int = 1000,
        activation: str = "relu",
        output_activation: str = "sigmoid",
        seed: int = 42,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.activation = activation
        self.output_activation = output_activation
        self.seed = seed
        self.weights_ = []
        self.biases_ = []
        self.losses_ = []

    def _initialize_weights(self, layer_dims: list) -> None:
        """Initialize weights with Xavier initialization."""
        rng = np.random.RandomState(self.seed)
        self.weights_ = []
        self.biases_ = []
        for i in range(len(layer_dims) - 1):
            bound = np.sqrt(6.0 / (layer_dims[i] + layer_dims[i + 1]))
            w = rng.uniform(-bound, bound, (layer_dims[i], layer_dims[i + 1]))
            b = np.zeros((1, layer_dims[i + 1]))
            self.weights_.append(w)
            self.biases_.append(b)

    def _activation(self, z: np.ndarray) -> np.ndarray:
        """Forward activation function."""
        if self.activation == "relu":
            return relu(z)
        return sigmoid(z)

    def _activation_derivative(self, z: np.ndarray) -> np.ndarray:
        """Derivative of the activation function."""
        if self.activation == "relu":
            return relu_derivative(z)
        return sigmoid_derivative(z)

    def _output_activation_fn(self, z: np.ndarray) -> np.ndarray:
        """Output activation."""
        if self.output_activation == "sigmoid":
            return sigmoid(z)
        return z

    def forward(self, X: np.ndarray) -> tuple:
        """
        Forward pass through the network.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        tuple of (cache, output)
            cache contains (A_prev, Z) for each layer for backprop,
            where A_prev is the input activation to that layer.
        """
        cache = []
        A_prev = X
        for i in range(len(self.weights_) - 1):
            Z = A_prev @ self.weights_[i] + self.biases_[i]
            A = self._activation(Z)
            cache.append((A_prev, Z))
            A_prev = A

        Z_out = A_prev @ self.weights_[-1] + self.biases_[-1]
        A_out = self._output_activation_fn(Z_out)
        cache.append((A_prev, Z_out))
        return cache, A_out

    def backward(self, X: np.ndarray, y: np.ndarray, cache: list) -> None:
        """
        Backward pass — compute gradients and update weights.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)
        cache : list of (A_prev, Z) tuples from forward pass
        """
        n = X.shape[0]
        y = y.reshape(-1, 1)
        n_layers = len(self.weights_)

        _, Z_out = cache[-1]

        if self.output_activation == "sigmoid":
            A_out = sigmoid(Z_out)
            dZ = (A_out - y) / n  # BCE + sigmoid: dJ/dZ = (ŷ - y)/n
        else:
            A_out = Z_out
            dZ = mse_gradient(y, A_out)  # MSE + linear: dJ/dZ = (2/n)(ŷ - y)

        for i in reversed(range(n_layers)):
            A_prev, Z = cache[i]

            if i < n_layers - 1:
                dZ = dZ * self._activation_derivative(Z)

            dW = A_prev.T @ dZ
            db = np.sum(dZ, axis=0, keepdims=True)

            self.weights_[i] -= self.learning_rate * dW
            self.biases_[i] -= self.learning_rate * db

            dZ = dZ @ self.weights_[i].T

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultiLayerPerceptron":
        """
        Train the network using backpropagation.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)

        n_features = X.shape[1]
        n_output = 1
        layer_dims = [n_features] + list(self.hidden_layer_sizes) + [n_output]
        self._initialize_weights(layer_dims)
        self.losses_ = []

        for _ in range(self.n_iter):
            cache, y_pred = self.forward(X)
            if self.output_activation == "sigmoid":
                loss = binary_cross_entropy(y.reshape(-1, 1), y_pred)
            else:
                loss = mse_loss(y.reshape(-1, 1), y_pred)
            self.losses_.append(loss)
            self.backward(X, y, cache)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict output for new data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        X = np.array(X, dtype=np.float64)
        _, output = self.forward(X)
        if self.output_activation == "sigmoid":
            return (output.flatten() >= 0.5).astype(int)
        return output.flatten()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities (only for sigmoid output).

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        _, output = self.forward(X)
        return output.flatten()
