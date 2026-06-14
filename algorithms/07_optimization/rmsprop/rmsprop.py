"""
RMSProp — From Scratch
=======================
Update rule:
    s = β · s  +  (1 - β) · (∇J(θ))²
    θ = θ - η · ∇J(θ) / (√s + ε)

Adapts the learning rate per-parameter by dividing by the RMS of past gradients.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class Rmsprop:
    """
    RMSProp (Root Mean Square Propagation) optimizer.

    RMSProp maintains a running average of squared gradients and divides
    the learning rate by the root-mean-square of recent gradients. This
    normalises the step size for each parameter, making it effective for
    non-stationary objectives and problems with noisy gradients.

    Parameters
    ----------
    learning_rate : float, default=0.001
        Step size multiplier.
    beta : float, default=0.9
        Decay rate for the squared-gradient moving average.
    epsilon : float, default=1e-8
        Small constant added to the denominator for numerical stability.

    Attributes
    ----------
    cache_ : np.ndarray or None
        Running average of squared gradients.
    """

    def __init__(self, learning_rate: float = 0.001, beta: float = 0.9, epsilon: float = 1e-8):
        self.learning_rate = learning_rate
        self.beta = beta
        self.epsilon = epsilon
        self.cache_: np.ndarray | None = None

    def step(self, gradients: np.ndarray, params: np.ndarray) -> np.ndarray:
        """
        Take one RMSProp step.

        Parameters
        ----------
        gradients : np.ndarray of shape (n_params,)
            Gradient of the loss function w.r.t. each parameter.
        params : np.ndarray of shape (n_params,)
            Current parameter values.

        Returns
        -------
        np.ndarray of shape (n_params,)
            Updated parameter values after the step.
        """
        if self.cache_ is None:
            self.cache_ = np.zeros_like(gradients)

        # s = β · s + (1 - β) · g²
        self.cache_ = self.beta * self.cache_ + (1 - self.beta) * gradients ** 2
        # θ = θ - η · g / (√s + ε)
        return params - self.learning_rate * gradients / (np.sqrt(self.cache_) + self.epsilon)

    def reset(self) -> None:
        """Reset the squared-gradient cache to None."""
        self.cache_ = None
