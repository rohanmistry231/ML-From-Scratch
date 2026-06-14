"""
Gradient Descent with Momentum — From Scratch
===============================================
Update rule:
    v = γ · v  +  η · ∇J(θ)
    θ = θ - v

Accumulates a velocity vector in the direction of persistent gradient.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class Momentum:
    """
    Gradient Descent with Momentum optimizer.

    Momentum accelerates gradient vectors in directions of persistent
    reduction, helping overcome small noisy gradients and speeding up
    convergence in ravines (areas where the surface curves more steeply
    in one direction than another).

    Parameters
    ----------
    learning_rate : float, default=0.01
        Step size multiplier.
    momentum : float, default=0.9
        Decay factor for the velocity term (typically 0.9 — 0.99).

    Attributes
    ----------
    velocity_ : np.ndarray or None
        Running exponentially-decayed average of past gradients.
    """

    def __init__(self, learning_rate: float = 0.01, momentum: float = 0.9):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocity_: np.ndarray | None = None

    def step(self, gradients: np.ndarray, params: np.ndarray) -> np.ndarray:
        """
        Take one momentum-accelerated gradient step.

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
        if self.velocity_ is None:
            self.velocity_ = np.zeros_like(gradients)

        # v = γ · v + η · ∇J(θ)
        self.velocity_ = self.momentum * self.velocity_ + self.learning_rate * gradients
        # θ = θ - v
        return params - self.velocity_

    def reset(self) -> None:
        """Reset the velocity buffer to None."""
        self.velocity_ = None
