"""
Batch Gradient Descent — From Scratch
======================================
Update rule:  θ = θ - η · ∇J(θ)
The gradient is computed using the entire training set at each step.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class BatchGradientDescent:
    """
    Batch Gradient Descent (Full-Batch) optimizer.

    At every step, the gradient of the loss w.r.t. every parameter is
    averaged over ALL training samples before making a single update.
    This yields a smooth, deterministic descent direction but can be
    slow for large datasets.

    Parameters
    ----------
    learning_rate : float, default=0.01
        Step size multiplier for each gradient step.

    Attributes
    ----------
    velocity_ : None
        Placeholder for API consistency with momentum-based optimizers.
    """

    def __init__(self, learning_rate: float = 0.01):
        self.learning_rate = learning_rate

    def step(self, gradients: np.ndarray, params: np.ndarray) -> np.ndarray:
        """
        Take one gradient descent step using the full-batch gradient.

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
        return params - self.learning_rate * gradients

    def reset(self) -> None:
        """Reset any internal state (no-op for vanilla BGD)."""
        pass
