"""
Stochastic Gradient Descent (SGD) — From Scratch
==================================================
Update rule:  θ = θ - η · ∇J(θ)
The gradient is computed using a single training sample at each step.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class StochasticGradientDescent:
    """
    Stochastic Gradient Descent (SGD) optimizer.

    At each step, the gradient is computed from just ONE training sample
    (or one sample at a time in the training loop). This introduces
    noise into the parameter updates, which can help escape shallow
    local minima but also means the loss curve won't decrease monotonically.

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
        Take one gradient descent step using a single-sample gradient.

        Parameters
        ----------
        gradients : np.ndarray of shape (n_params,)
            Gradient of the loss function w.r.t. each parameter,
            computed from a single training sample.
        params : np.ndarray of shape (n_params,)
            Current parameter values.

        Returns
        -------
        np.ndarray of shape (n_params,)
            Updated parameter values after the step.
        """
        return params - self.learning_rate * gradients

    def reset(self) -> None:
        """Reset any internal state (no-op for vanilla SGD)."""
        pass
