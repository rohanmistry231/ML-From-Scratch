import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "02_supervised_classification", "naive_bayes_gaussian"))
from naive_bayes_gaussian import GaussianNaiveBayes

class TestGaussianNaiveBayes:
    def test_simple_2class_2feature(self):
        np.random.seed(42)
        X = np.vstack([
            np.random.randn(20, 2) + [1, 1],
            np.random.randn(20, 2) + [4, 4],
        ])
        y = np.repeat([0, 1], 20)
        gnb = GaussianNaiveBayes()
        gnb.fit(X, y)
        preds = gnb.predict(X)
        acc = np.mean(preds == y)
        assert acc >= 0.8

    def test_predict_proba(self):
        np.random.seed(42)
        X = np.random.randn(10, 2)
        y = np.array([0] * 5 + [1] * 5)
        gnb = GaussianNaiveBayes()
        gnb.fit(X, y)
        probas = gnb.predict_proba(X)
        assert probas.shape == (10, 2)
        assert np.allclose(probas.sum(axis=1), 1.0)

    def test_sklearn_agreement(self, synthetic_classification_data):
        pytest.importorskip("sklearn")
        X_train, X_test, y_train, y_test = synthetic_classification_data
        from sklearn.naive_bayes import GaussianNB
        sk = GaussianNB()
        sk.fit(X_train, y_train)
        sk_pred = sk.predict(X_test)
        gnb = GaussianNaiveBayes()
        gnb.fit(X_train, y_train)
        our_pred = gnb.predict(X_test)
        acc = np.mean(our_pred == sk_pred)
        assert acc >= 0.7
