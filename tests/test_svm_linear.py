import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "02_supervised_classification", "svm_linear"))
from svm_linear import LinearSVM

class TestLinearSVM:
    def test_linearly_separable(self):
        np.random.seed(42)
        X = np.vstack([
            np.random.randn(20, 2) + [-2, -2],
            np.random.randn(20, 2) + [2, 2],
        ])
        y = np.array([0] * 20 + [1] * 20)
        svm = LinearSVM(learning_rate=0.01, n_iter=1000, C=10.0)
        svm.fit(X, y)
        preds = svm.predict(X)
        acc = np.mean(preds == y)
        assert acc >= 0.9

    def test_decision_function(self):
        np.random.seed(42)
        X = np.random.randn(10, 2)
        y = np.array([0] * 5 + [1] * 5)
        svm = LinearSVM(learning_rate=0.01, n_iter=100)
        svm.fit(X, y)
        scores = svm.decision_function(X)
        assert scores.shape == (10,)

    def test_sklearn_agreement(self, synthetic_classification_data):
        pytest.importorskip("sklearn")
        X_train, X_test, y_train, y_test = synthetic_classification_data
        from sklearn.svm import LinearSVC
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_train)
        Xs_test = scaler.transform(X_test)
        sk = LinearSVC(C=1.0, max_iter=2000, dual='auto', random_state=42)
        sk.fit(Xs, y_train)
        sk_pred = sk.predict(Xs_test)
        svm = LinearSVM(learning_rate=0.001, n_iter=2000, C=1.0)
        svm.fit(Xs, y_train)
        our_pred = svm.predict(Xs_test)
        acc = np.mean(our_pred == sk_pred)
        assert acc >= 0.6
