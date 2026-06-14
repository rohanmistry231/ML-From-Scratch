import numpy as np
import pytest
import sys, os
BASE = os.path.join(os.path.dirname(__file__), "..", "algorithms", "07_optimization")
sys.path.insert(0, os.path.join(BASE, "batch_gradient_descent"))
from batch_gradient_descent import BatchGradientDescent
sys.path.insert(0, os.path.join(BASE, "stochastic_gradient_descent"))
from stochastic_gradient_descent import StochasticGradientDescent
sys.path.insert(0, os.path.join(BASE, "mini_batch_gradient_descent"))
from mini_batch_gradient_descent import MiniBatchGradientDescent
sys.path.insert(0, os.path.join(BASE, "momentum"))
from momentum import Momentum
sys.path.insert(0, os.path.join(BASE, "rmsprop"))
from rmsprop import Rmsprop
sys.path.insert(0, os.path.join(BASE, "adam"))
from adam import Adam

def _mse_gradient(X, y, weights):
    y_pred = X @ weights
    return 2 * X.T @ (y_pred - y) / len(y)

def _train_with_optimizer(opt, X, y, n_steps=200):
    np.random.seed(42)
    weights = np.random.randn(X.shape[1]) * 0.01
    losses = []
    for _ in range(n_steps):
        y_pred = X @ weights
        loss = np.mean((y_pred - y) ** 2)
        losses.append(loss)
        grad = _mse_gradient(X, y, weights)
        opt.reset()
        weights = opt.step(grad, weights)
    return losses


class TestOptimizers:
    @pytest.fixture
    def simple_regression_data(self):
        np.random.seed(42)
        X = np.random.randn(100, 3)
        true_w = np.array([1.5, -2.0, 0.8])
        y = X @ true_w + np.random.randn(100) * 0.2
        return X, y

    def test_batch_gd(self, simple_regression_data):
        X, y = simple_regression_data
        opt = BatchGradientDescent(learning_rate=0.1)
        losses = _train_with_optimizer(opt, X, y)
        assert losses[-1] < losses[0]
        assert losses[-1] < 1.0

    def test_stochastic_gd(self, simple_regression_data):
        X, y = simple_regression_data
        opt = StochasticGradientDescent(learning_rate=0.1)
        losses = _train_with_optimizer(opt, X, y)
        assert losses[-1] < losses[0]

    def test_mini_batch_gd(self, simple_regression_data):
        X, y = simple_regression_data
        opt = MiniBatchGradientDescent(learning_rate=0.1)
        losses = _train_with_optimizer(opt, X, y)
        assert losses[-1] < losses[0]

    def test_momentum(self, simple_regression_data):
        X, y = simple_regression_data
        opt = Momentum(learning_rate=0.1, momentum=0.9)
        losses = _train_with_optimizer(opt, X, y)
        assert losses[-1] < losses[0]
        assert losses[-1] < 1.0

    def test_rmsprop(self, simple_regression_data):
        X, y = simple_regression_data
        opt = Rmsprop(learning_rate=0.1, beta=0.9)
        losses = _train_with_optimizer(opt, X, y)
        assert losses[-1] < losses[0]
        assert losses[-1] < 1.0

    def test_adam(self, simple_regression_data):
        X, y = simple_regression_data
        opt = Adam(learning_rate=0.1, beta1=0.9, beta2=0.999)
        losses = _train_with_optimizer(opt, X, y)
        assert losses[-1] < losses[0]
        assert losses[-1] < 1.0
