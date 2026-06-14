import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "02_supervised_classification", "logistic_regression"))
from logistic_regression import LogisticRegression

class TestLogisticRegression:
    def test_perfect_separation(self):
        np.random.seed(42)
        X = np.array([[1, 0], [2, 0], [3, 0], [10, 1], [11, 1], [12, 1]], dtype=float)
        y = np.array([0, 0, 0, 1, 1, 1])
        model = LogisticRegression(learning_rate=0.1, n_iter=2000)
        model.fit(X, y)
        preds = model.predict(X)
        assert np.array_equal(preds, y)

    def test_predict_proba_shape(self, synthetic_classification_data):
        X_train, X_test, y_train, y_test = synthetic_classification_data
        model = LogisticRegression(learning_rate=0.1, n_iter=500)
        model.fit(X_train, y_train)
        probas = model.predict_proba(X_test)
        assert probas.shape == (len(y_test), 3)
        assert np.allclose(probas.sum(axis=1), 1.0)

    def test_sklearn_agreement(self, synthetic_classification_data):
        pytest.importorskip("sklearn")
        X_train, X_test, y_train, y_test = synthetic_classification_data
        from sklearn.linear_model import LogisticRegression as SKLR
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_train)
        Xs_test = scaler.transform(X_test)
        sk = SKLR(max_iter=2000, multi_class='multinomial', solver='lbfgs')
        sk.fit(Xs, y_train)
        sk_pred = sk.predict(Xs_test)
        model = LogisticRegression(learning_rate=0.1, n_iter=2000)
        model.fit(Xs, y_train)
        our_pred = model.predict(Xs_test)
        acc = np.mean(our_pred == sk_pred)
        assert acc >= 0.6
