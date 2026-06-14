"""
Mini-Batch Gradient Descent — From Scratch
============================================
Update rule:  θ = θ - η · ∇J(θ)
The gradient is computed using a mini-batch of training samples at each step.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class MiniBatchGradientDescent:
    """
    Mini-Batch Gradient Descent optimizer.

    At each step, the gradient is computed using a small random subset
    (mini-batch) of training samples. This strikes a balance between
    the smoothness of full-batch GD and the speed / noise of pure SGD.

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
        Take one gradient descent step using a mini-batch gradient.

        Parameters
        ----------
        gradients : np.ndarray of shape (n_params,)
            Gradient of the loss function w.r.t. each parameter,
            averaged over the current mini-batch.
        params : np.ndarray of shape (n_params,)
            Current parameter values.

        Returns
        -------
        np.ndarray of shape (n_params,)
            Updated parameter values after the step.
        """
        return params - self.learning_rate * gradients

    def reset(self) -> None:
        """Reset any internal state (no-op for vanilla MBGD)."""
        pass
