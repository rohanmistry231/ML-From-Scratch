"""
Autoencoder — From Scratch
============================
Unsupervised neural network for representation learning.
The network learns to reconstruct its input through a bottleneck
(compressed latent representation).

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np

from utils.activations import sigmoid, sigmoid_derivative, relu, relu_derivative
from utils.losses import mse_loss, mse_gradient


class Autoencoder:
    """
    Autoencoder — unsupervised representation learning.

    Architecture: input → encoder → latent → decoder → output (reconstruction)

    The encoder compresses the input into a lower-dimensional latent space,
    and the decoder reconstructs the original input from the latent code.

    Parameters
    ----------
    encoding_dim : int, default=2
        Dimension of the bottleneck (latent code).
    hidden_dims : tuple of int, default=(32, 16)
        Number of neurons in encoder hidden layers (decoder mirrors).
    learning_rate : float, default=0.01
        Step size for gradient descent.
    n_iter : int, default=1000
        Number of training epochs.
    activation : str, default='relu'
        Activation for hidden layers: 'relu' or 'sigmoid'.
    seed : int, default=42
        Random seed for reproducibility.

    Attributes
    ----------
    losses_ : list of float
        Reconstruction MSE loss after each epoch.
    """

    def __init__(
        self,
        encoding_dim: int = 2,
        hidden_dims: tuple = (32, 16),
        learning_rate: float = 0.01,
        n_iter: int = 1000,
        activation: str = "relu",
        seed: int = 42,
    ):
        self.encoding_dim = encoding_dim
        self.hidden_dims = hidden_dims
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.activation = activation
        self.seed = seed
        self.weights_ = []
        self.biases_ = []
        self.losses_ = []

    def _act(self, z: np.ndarray) -> np.ndarray:
        """Forward activation."""
        if self.activation == "relu":
            return relu(z)
        return sigmoid(z)

    def _act_deriv(self, z: np.ndarray) -> np.ndarray:
        """Activation derivative."""
        if self.activation == "relu":
            return relu_derivative(z)
        return sigmoid_derivative(z)

    def _initialize_weights(self, input_dim: int) -> None:
        """Initialize encoder and decoder weights (mirrored architecture)."""
        rng = np.random.RandomState(self.seed)

        encoder_dims = [input_dim] + list(self.hidden_dims) + [self.encoding_dim]
        decoder_dims = [self.encoding_dim] + list(reversed(self.hidden_dims)) + [input_dim]

        self.weights_ = []
        self.biases_ = []

        for dims in [encoder_dims, decoder_dims]:
            for i in range(len(dims) - 1):
                bound = np.sqrt(6.0 / (dims[i] + dims[i + 1]))
                w = rng.uniform(-bound, bound, (dims[i], dims[i + 1]))
                b = np.zeros((1, dims[i + 1]))
                self.weights_.append(w)
                self.biases_.append(b)

    def forward(self, X: np.ndarray) -> tuple:
        """
        Forward pass through encoder then decoder.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        tuple of (hidden, reconstruction)
        """
        A = X
        encoder_activations = [A]

        n_encoder_layers = len(self.hidden_dims) + 1

        for i in range(n_encoder_layers):
            Z = A @ self.weights_[i] + self.biases_[i]
            if i < n_encoder_layers - 1:
                A = self._act(Z)
            else:
                A = Z
            encoder_activations.append(A)

        latent = A

        A = latent
        for i in range(n_encoder_layers, len(self.weights_)):
            Z = A @ self.weights_[i] + self.biases_[i]
            A = self._act(Z) if i < len(self.weights_) - 1 else Z
            encoder_activations.append(A)

        reconstruction = A
        return encoder_activations, latent, reconstruction

    def backward(self, X: np.ndarray, activations: list, reconstruction: np.ndarray) -> None:
        """
        Backward pass — compute gradients and update weights.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        activations : list from forward pass
        reconstruction : np.ndarray of shape (n_samples, n_features)
        """
        n = X.shape[0]
        n_total_layers = len(self.weights_)
        n_encoder_layers = len(self.hidden_dims) + 1

        dA = mse_gradient(X, reconstruction).reshape(X.shape)

        for i in reversed(range(n_total_layers)):
            A_prev = activations[i]
            Z = A_prev @ self.weights_[i] + self.biases_[i]

            is_decoder_last = (i == n_total_layers - 1)
            is_encoder_last = (i == n_encoder_layers - 1)

            if is_decoder_last:
                dZ = dA * sigmoid_derivative(Z)
            elif not is_encoder_last:
                dZ = dA * self._act_deriv(Z)
            else:
                dZ = dA

            dW = A_prev.T @ dZ
            db = np.sum(dZ, axis=0, keepdims=True)

            self.weights_[i] -= self.learning_rate * (dW / n)
            self.biases_[i] -= self.learning_rate * (db / n)

            dA = dZ @ self.weights_[i].T

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "Autoencoder":
        """
        Train the autoencoder to reconstruct the input (unsupervised).

        The 'y' parameter is ignored; the target is the input X itself.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : ignored

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        self._initialize_weights(X.shape[1])
        self.losses_ = []

        for _ in range(self.n_iter):
            activations, latent, reconstruction = self.forward(X)
            loss = mse_loss(X, reconstruction)
            self.losses_.append(loss)
            self.backward(X, activations, reconstruction)

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Encode data into latent representation.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, encoding_dim)
        """
        X = np.array(X, dtype=np.float64)
        _, latent, _ = self.forward(X)
        return latent

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        """
        Reconstruct data (full forward pass).

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_features)
        """
        X = np.array(X, dtype=np.float64)
        _, _, reconstruction = self.forward(X)
        return reconstruction

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Alias for reconstruct."""
        return self.reconstruct(X)
