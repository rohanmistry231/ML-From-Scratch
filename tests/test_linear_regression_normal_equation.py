import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "01_supervised_regression", "linear_regression_normal_equation"))
from linear_regression_normal_equation import LinearRegressionNormalEquation

class TestLinearRegressionNormalEquation:
    def test_fit_predict(self, synthetic_regression_data):
        X_train, X_test, y_train, y_test = synthetic_regression_data
        model = LinearRegressionNormalEquation(fit_intercept=True)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        assert y_pred.shape == y_test.shape
        assert np.all(np.isfinite(y_pred))

    def test_perfect_fit(self):
        X = np.array([[1], [2], [3], [4]], dtype=float)
        y = 2 * X[:, 0] + 1
        model = LinearRegressionNormalEquation(fit_intercept=True)
        model.fit(X, y)
        y_pred = model.predict(X)
        assert np.allclose(y_pred, y, atol=1e-10)

    def test_sklearn_agreement(self, synthetic_regression_data):
        pytest.importorskip("sklearn")
        X_train, X_test, y_train, y_test = synthetic_regression_data
        from sklearn.linear_model import LinearRegression
        sk = LinearRegression()
        sk.fit(X_train, y_train)
        sk_pred = sk.predict(X_test)
        model = LinearRegressionNormalEquation()
        model.fit(X_train, y_train)
        our_pred = model.predict(X_test)
        assert np.allclose(our_pred, sk_pred, atol=1e-8)
