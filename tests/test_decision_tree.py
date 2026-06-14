import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "02_supervised_classification", "decision_tree_classifier"))
from decision_tree_classifier import DecisionTreeClassifier

class TestDecisionTreeClassifier:
    def test_xor_like_data(self):
        np.random.seed(42)
        X = np.random.randn(80, 2)
        y = np.where((X[:, 0] * X[:, 1]) > 0, 1, 0)
        dt = DecisionTreeClassifier(max_depth=None)
        dt.fit(X, y)
        preds = dt.predict(X)
        acc = np.mean(preds == y)
        assert acc >= 0.9

    def test_perfect_fit_no_depth_limit(self):
        np.random.seed(42)
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([0, 1, 1, 0])
        dt = DecisionTreeClassifier(max_depth=None)
        dt.fit(X, y)
        preds = dt.predict(X)
        assert np.array_equal(preds, y)

    def test_sklearn_agreement(self, synthetic_classification_data):
        pytest.importorskip("sklearn")
        X_train, X_test, y_train, y_test = synthetic_classification_data
        from sklearn.tree import DecisionTreeClassifier as SKDT
        sk = SKDT(max_depth=5, random_state=42)
        sk.fit(X_train, y_train)
        sk_pred = sk.predict(X_test)
        dt = DecisionTreeClassifier(max_depth=5)
        dt.fit(X_train, y_train)
        our_pred = dt.predict(X_test)
        acc = np.mean(our_pred == sk_pred)
        assert acc >= 0.7
