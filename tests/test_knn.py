import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "02_supervised_classification", "k_nearest_neighbors"))
from k_nearest_neighbors import KNeighborsClassifier

class TestKNeighborsClassifier:
    def test_k1_perfect_on_train(self):
        np.random.seed(42)
        X = np.random.randn(30, 2)
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        knn = KNeighborsClassifier(n_neighbors=1)
        knn.fit(X, y)
        preds = knn.predict(X)
        assert np.array_equal(preds, y)

    def test_different_k_values(self):
        np.random.seed(42)
        X = np.random.randn(50, 2)
        y = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1).astype(int)
        X_train, X_test = X[:30], X[30:]
        y_train, y_test = y[:30], y[30:]
        for k in [1, 3, 5]:
            knn = KNeighborsClassifier(n_neighbors=k)
            knn.fit(X_train, y_train)
            preds = knn.predict(X_test)
            assert preds.shape == y_test.shape

    def test_sklearn_agreement(self, synthetic_classification_data):
        pytest.importorskip("sklearn")
        X_train, X_test, y_train, y_test = synthetic_classification_data
        from sklearn.neighbors import KNeighborsClassifier as SKKNN
        sk = SKKNN(n_neighbors=5)
        sk.fit(X_train, y_train)
        sk_pred = sk.predict(X_test)
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X_train, y_train)
        our_pred = knn.predict(X_test)
        acc = np.mean(our_pred == sk_pred)
        assert acc >= 0.7
