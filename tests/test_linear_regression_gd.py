import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "01_supervised_regression", "linear_regression_gradient_descent"))
from linear_regression_gradient_descent import LinearRegressionGD

class TestLinearRegressionGD:
    def test_fit_predict(self, synthetic_regression_data):
        X_train, X_test, y_train, y_test = synthetic_regression_data
        model = LinearRegressionGD(learning_rate=0.01, n_iterations=500)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        assert y_pred.shape == y_test.shape
        assert np.all(np.isfinite(y_pred))

    def test_loss_decreases(self):
        np.random.seed(42)
        X = np.random.randn(50, 2)
        y = X[:, 0] * 3 - X[:, 1] * 2 + 1 + np.random.randn(50) * 0.1
        model = LinearRegressionGD(learning_rate=0.1, n_iterations=200)
        model.fit(X, y)
        assert model.loss_history_[-1] < model.loss_history_[0]

    def test_sklearn_agreement(self, synthetic_regression_data):
        pytest.importorskip("sklearn")
        X_train, X_test, y_train, y_test = synthetic_regression_data
        from sklearn.linear_model import LinearRegression
        sk = LinearRegression()
        sk.fit(X_train, y_train)
        sk_pred = sk.predict(X_test)
        model = LinearRegressionGD(learning_rate=0.01, n_iterations=1000)
        model.fit(X_train, y_train)
        our_pred = model.predict(X_test)
        assert np.allclose(our_pred, sk_pred, atol=1e-1)
