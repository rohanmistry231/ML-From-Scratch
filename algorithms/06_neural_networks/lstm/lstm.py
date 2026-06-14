"""
Long Short-Term Memory (LSTM) — From Scratch
===============================================
An LSTM network with forget, input, and output gates that
control information flow, trained via backpropagation through time.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np

from utils.activations import sigmoid, tanh, tanh_derivative


class Lstm:
    """
    Long Short-Term Memory network.

    Core gates:
        f_t = σ(x_t @ W_xf + h_{t-1} @ W_hf + b_f)    — forget gate
        i_t = σ(x_t @ W_xi + h_{t-1} @ W_hi + b_i)    — input gate
        o_t = σ(x_t @ W_xo + h_{t-1} @ W_ho + b_o)    — output gate
        c̃_t = tanh(x_t @ W_xc + h_{t-1} @ W_hc + b_c) — candidate cell
        c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t               — cell state
        h_t = o_t ⊙ tanh(c_t)                          — hidden state

    Parameters
    ----------
    hidden_size : int, default=32
        Number of hidden/cell units.
    learning_rate : float, default=0.01
        Step size for gradient descent.
    n_iter : int, default=500
        Number of training epochs.
    seed : int, default=42
        Random seed for reproducibility.

    Attributes
    ----------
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
        self.params = {}
        self.losses_ = []

    def _initialize_weights(self, input_size: int, output_size: int) -> None:
        """Initialize all gate weights and biases."""
        rng = np.random.RandomState(self.seed)
        h = self.hidden_size
        gates = ["f", "i", "o", "c"]
        for g in gates:
            self.params[f"W_x{g}"] = rng.randn(input_size, h) * 0.1
            self.params[f"W_h{g}"] = rng.randn(h, h) * 0.1
            self.params[f"b_{g}"] = np.zeros((1, h))
        self.params["W_hy"] = rng.randn(h, output_size) * 0.1
        self.params["b_y"] = np.zeros((1, output_size))

    def forward(self, X: np.ndarray) -> tuple:
        """
        Forward pass through the LSTM.

        Parameters
        ----------
        X : np.ndarray of shape (seq_len, input_size)

        Returns
        -------
        tuple of (cache, outputs)
            cache: dict with all gate activations for BPTT
            outputs: predictions of shape (seq_len, output_size)
        """
        seq_len = X.shape[0]
        h = self.hidden_size

        h_t = np.zeros((1, h))
        c_t = np.zeros((1, h))

        cache = {
            "x": [], "h": [], "c": [],
            "f": [], "i": [], "o": [], "c_tilde": [],
            "outputs": [],
        }

        for t in range(seq_len):
            x_t = X[t].reshape(1, -1)

            f = sigmoid(x_t @ self.params["W_xf"] + h_t @ self.params["W_hf"] + self.params["b_f"])
            i = sigmoid(x_t @ self.params["W_xi"] + h_t @ self.params["W_hi"] + self.params["b_i"])
            o = sigmoid(x_t @ self.params["W_xo"] + h_t @ self.params["W_ho"] + self.params["b_o"])
            c_tilde = tanh(x_t @ self.params["W_xc"] + h_t @ self.params["W_hc"] + self.params["b_c"])
            c_t = f * c_t + i * c_tilde
            h_t = o * tanh(c_t)
            y_t = h_t @ self.params["W_hy"] + self.params["b_y"]

            cache["x"].append(x_t)
            cache["h"].append(h_t)
            cache["c"].append(c_t)
            cache["f"].append(f)
            cache["i"].append(i)
            cache["o"].append(o)
            cache["c_tilde"].append(c_tilde)
            cache["outputs"].append(y_t)

        return cache, np.vstack(cache["outputs"])

    def backward(self, X: np.ndarray, y_true: np.ndarray, cache: dict, outputs: np.ndarray) -> None:
        """
        Backward pass through time for the LSTM.

        Parameters
        ----------
        X : np.ndarray of shape (seq_len, input_size)
        y_true : np.ndarray of shape (seq_len, output_size)
        cache : dict from forward pass
        outputs : np.ndarray of shape (seq_len, output_size)
        """
        seq_len = X.shape[0]
        n = seq_len
        h_size = self.hidden_size

        grads = {}
        for key in self.params:
            grads[key] = np.zeros_like(self.params[key])

        d_h_next = np.zeros((1, h_size))
        d_c_next = np.zeros((1, h_size))

        for t in reversed(range(seq_len)):
            y_t = cache["outputs"][t]
            dy = (y_t - y_true[t].reshape(1, -1)) / n
            grads["W_hy"] += cache["h"][t].T @ dy
            grads["b_y"] += dy

            d_h = dy @ self.params["W_hy"].T + d_h_next
            c_t = cache["c"][t]
            o_t = cache["o"][t]

            d_o = d_h * tanh(c_t)
            d_c = d_h * o_t * tanh_derivative(c_t) + d_c_next

            c_prev = cache["c"][t - 1] if t > 0 else np.zeros((1, h_size))
            f_t = cache["f"][t]
            i_t = cache["i"][t]
            c_tilde_t = cache["c_tilde"][t]

            d_f = d_c * c_prev * f_t * (1 - f_t)
            d_i = d_c * c_tilde_t * i_t * (1 - i_t)
            d_c_tilde = d_c * i_t * tanh_derivative(c_tilde_t)

            x_t = cache["x"][t]
            h_prev = cache["h"][t - 1] if t > 0 else np.zeros((1, h_size))

            gates_info = [
                ("f", d_f), ("i", d_i), ("o", d_o * o_t * (1 - o_t)), ("c", d_c_tilde)
            ]

            for g, d_gate in gates_info:
                grads[f"W_x{g}"] += x_t.T @ d_gate
                grads[f"W_h{g}"] += h_prev.T @ d_gate
                grads[f"b_{g}"] += d_gate

            d_h_next = (d_f @ self.params["W_hf"].T + d_i @ self.params["W_hi"].T
                        + (d_o * o_t * (1 - o_t)) @ self.params["W_ho"].T
                        + d_c_tilde @ self.params["W_hc"].T)
            d_c_next = d_c * f_t

        for key in self.params:
            self.params[key] -= self.learning_rate * grads[key]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Lstm":
        """
        Train the LSTM using BPTT.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, seq_len, input_size)
        y : np.ndarray of shape (n_samples, seq_len, output_size)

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
                cache, outputs = self.forward(X[i])
                loss = np.mean((outputs - y[i]) ** 2)
                epoch_loss += loss
                self.backward(X[i], y[i], cache, outputs)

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
