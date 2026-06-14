"""
Vanilla Recurrent Neural Network (RNN) — From Scratch
=======================================================
A simple recurrent network for sequence prediction, trained
with backpropagation through time (BPTT).

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np

from utils.activations import tanh, tanh_derivative


class RnnVanilla:
    """
    Vanilla Recurrent Neural Network.

    Processes a sequence one time-step at a time, maintaining
    a hidden state that carries information across steps.

        h_t = tanh(x_t @ W_xh + h_{t-1} @ W_hh + b_h)
        y_t = h_t @ W_hy + b_y

    Parameters
    ----------
    hidden_size : int, default=32
        Number of hidden units.
    learning_rate : float, default=0.01
        Step size for gradient descent.
    n_iter : int, default=500
        Number of training epochs.
    seed : int, default=42
        Random seed for reproducibility.

    Attributes
    ----------
    W_xh : np.ndarray of shape (input_size, hidden_size)
        Input-to-hidden weight matrix.
    W_hh : np.ndarray of shape (hidden_size, hidden_size)
        Hidden-to-hidden weight matrix.
    W_hy : np.ndarray of shape (hidden_size, output_size)
        Hidden-to-output weight matrix.
    b_h : np.ndarray of shape (1, hidden_size)
        Hidden bias.
    b_y : np.ndarray of shape (1, output_size)
        Output bias.
    losses_ : list of float
        MSE loss after each epoch.
    """

    def __init__(
        self,
        hidden_size: int = 32,
        learning_rate: float = 0.01,
        n_iter: int = 500,
        seed: int = 42,
    ):
        self.hidden_size = hidden_size
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.seed = seed
        self.W_xh = None
        self.W_hh = None
        self.W_hy = None
        self.b_h = None
        self.b_y = None
        self.losses_ = []

    def _initialize_weights(self, input_size: int, output_size: int) -> None:
        """Initialize weights with small random values (Xavier-like)."""
        rng = np.random.RandomState(self.seed)
        self.W_xh = rng.randn(input_size, self.hidden_size) * 0.1
        self.W_hh = rng.randn(self.hidden_size, self.hidden_size) * 0.1
        self.W_hy = rng.randn(self.hidden_size, output_size) * 0.1
        self.b_h = np.zeros((1, self.hidden_size))
        self.b_y = np.zeros((1, output_size))

    def forward(self, X: np.ndarray) -> tuple:
        """
        Forward pass through the sequence.

        Parameters
        ----------
        X : np.ndarray of shape (seq_len, input_size)
            Input sequence (one timestep per row).

        Returns
        -------
        tuple of (hidden_states, output)
            hidden_states: list of h_t for each timestep
            output: predictions of shape (seq_len, output_size)
        """
        seq_len = X.shape[0]
        h = np.zeros((1, self.hidden_size))
        hidden_states = []
        outputs = []

        for t in range(seq_len):
            x_t = X[t].reshape(1, -1)
            h = tanh(x_t @ self.W_xh + h @ self.W_hh + self.b_h)
            y_t = h @ self.W_hy + self.b_y
            hidden_states.append(h)
            outputs.append(y_t)

        return hidden_states, np.vstack(outputs)

    def backward(self, X: np.ndarray, y_true: np.ndarray, hidden_states: list, outputs: np.ndarray) -> None:
        """
        Backward pass through time (BPTT).

        Parameters
        ----------
        X : np.ndarray of shape (seq_len, input_size)
        y_true : np.ndarray of shape (seq_len, output_size)
        hidden_states : list of np.ndarray
        outputs : np.ndarray of shape (seq_len, output_size)
        """
        seq_len = X.shape[0]
        n = seq_len

        dW_xh = np.zeros_like(self.W_xh)
        dW_hh = np.zeros_like(self.W_hh)
        dW_hy = np.zeros_like(self.W_hy)
        db_h = np.zeros_like(self.b_h)
        db_y = np.zeros_like(self.b_y)

        d_h_next = np.zeros((1, self.hidden_size))

        for t in reversed(range(seq_len)):
            y_t = outputs[t].reshape(1, -1)
            y_true_t = y_true[t].reshape(1, -1)
            dy = (y_t - y_true_t) / n
            dW_hy += hidden_states[t].T @ dy
            db_y += dy

            d_h = dy @ self.W_hy.T + d_h_next
            d_tanh = d_h * tanh_derivative(hidden_states[t])
            x_t = X[t].reshape(1, -1)

            dW_xh += x_t.T @ d_tanh
            dW_hh += (hidden_states[t - 1] if t > 0 else np.zeros((1, self.hidden_size))).T @ d_tanh
            db_h += d_tanh

            d_h_next = d_tanh @ self.W_hh.T

        self.W_xh -= self.learning_rate * dW_xh
        self.W_hh -= self.learning_rate * dW_hh
        self.W_hy -= self.learning_rate * dW_hy
        self.b_h -= self.learning_rate * db_h
        self.b_y -= self.learning_rate * db_y

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RnnVanilla":
        """
        Train the RNN using Backpropagation Through Time (BPTT).

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, seq_len, input_size)
            Training sequences.
        y : np.ndarray of shape (n_samples, seq_len, output_size)
            Target sequences.

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y, dtype=np.float64)
        n_samples, seq_len, input_size = X.shape
        output_size = y.shape[2]
        self._initialize_weights(input_size, output_size)
        self.losses_ = []

        for _ in range(self.n_iter):
            epoch_loss = 0.0
            for i in range(n_samples):
                hidden_states, outputs = self.forward(X[i])
                loss = np.mean((outputs - y[i]) ** 2)
                epoch_loss += loss
                self.backward(X[i], y[i], hidden_states, outputs)

            self.losses_.append(epoch_loss / n_samples)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict output sequences.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, seq_len, input_size)

        Returns
        -------
        np.ndarray of shape (n_samples, seq_len, output_size)
        """
        X = np.array(X, dtype=np.float64)
        n_samples = X.shape[0]
        all_outputs = []
        for i in range(n_samples):
            _, outputs = self.forward(X[i])
            all_outputs.append(outputs)
        return np.array(all_outputs)
