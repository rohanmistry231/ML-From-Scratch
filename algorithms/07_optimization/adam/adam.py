"""
Adam Optimizer — From Scratch
==============================
Combines Momentum + RMSProp:
    m = β₁ · m + (1 - β₁) · g
    v = β₂ · v + (1 - β₂) · g²
    m̂ = m / (1 - β₁ᵗ)
    v̂ = v / (1 - β₂ᵗ)
    θ = θ - η · m̂ / (√v̂ + ε)

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class Adam:
    """
    Adam (Adaptive Moment Estimation) optimizer.

    Adam combines the benefits of Momentum (which smooths the gradient
    direction) and RMSProp (which adapts the learning rate per parameter).
    It maintains running averages of both the gradient and its square, and
    applies bias correction to account for initialisation at zero.

    Parameters
    ----------
    learning_rate : float, default=0.001
        Step size multiplier.
    beta1 : float, default=0.9
        Exponential decay rate for the first moment (mean) estimate.
    beta2 : float, default=0.999
        Exponential decay rate for the second moment (uncentred variance) estimate.
    epsilon : float, default=1e-8
        Small constant added to the denominator for numerical stability.

    Attributes
    ----------
    m_ : np.ndarray or None
        First moment (mean of gradients).
    v_ : np.ndarray or None
        Second moment (uncentred variance of gradients).
    t_ : int
        Timestep counter for bias correction.
    """

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m_: np.ndarray | None = None
        self.v_: np.ndarray | None = None
        self.t_: int = 0

    def step(self, gradients: np.ndarray, params: np.ndarray) -> np.ndarray:
        """
        Take one Adam optimisation step.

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
        if self.m_ is None:
            self.m_ = np.zeros_like(gradients)
            self.v_ = np.zeros_like(gradients)

        self.t_ += 1

        # Biased first and second moment estimates
        self.m_ = self.beta1 * self.m_ + (1 - self.beta1) * gradients
        self.v_ = self.beta2 * self.v_ + (1 - self.beta2) * gradients ** 2

        # Bias correction
        m_hat = self.m_ / (1 - self.beta1 ** self.t_)
        v_hat = self.v_ / (1 - self.beta2 ** self.t_)

        # Update
        return params - self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)

    def reset(self) -> None:
        """Reset moment estimates and timestep counter."""
        self.m_ = None
        self.v_ = None
        self.t_ = 0
