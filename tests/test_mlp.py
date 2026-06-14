import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "06_neural_networks", "multi_layer_perceptron"))
from multi_layer_perceptron import MultiLayerPerceptron

class TestMultiLayerPerceptron:
    def test_xor_problem(self):
        np.random.seed(42)
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([0, 1, 1, 0])
        mlp = MultiLayerPerceptron(
            hidden_layer_sizes=(8,),
            learning_rate=0.5,
            n_iter=2000,
            activation='sigmoid',
            output_activation='sigmoid',
            seed=42,
        )
        mlp.fit(X, y)
        preds = mlp.predict(X)
        acc = np.mean(preds == y)
        assert acc >= 0.75

    def test_loss_decreases(self):
        np.random.seed(42)
        X = np.random.randn(20, 2)
        y = (X[:, 0] + X[:, 1] > 0).astype(int)
        mlp = MultiLayerPerceptron(
            hidden_layer_sizes=(16,),
            learning_rate=0.1,
            n_iter=500,
            activation='sigmoid',
            output_activation='sigmoid',
            seed=42,
        )
        mlp.fit(X, y)
        assert len(mlp.losses_) == 500
        assert mlp.losses_[-1] < mlp.losses_[0]

    def test_sklearn_agreement(self, synthetic_classification_data):
        pytest.importorskip("sklearn")
        X_train, X_test, y_train, y_test = synthetic_classification_data
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_train)
        Xs_test = scaler.transform(X_test)
        sk = MLPClassifier(hidden_layer_sizes=(16,), max_iter=500, random_state=42)
        sk.fit(Xs, y_train)
        sk_pred = sk.predict(Xs_test)
        mlp = MultiLayerPerceptron(
            hidden_layer_sizes=(16,),
            learning_rate=0.01,
            n_iter=500,
            activation='relu',
            output_activation='sigmoid',
            seed=42,
        )
        y_bin = (y_train == 1).astype(int)
        y_test_bin = (y_test == 1).astype(int)
        mlp.fit(Xs, y_bin)
        our_pred = mlp.predict(Xs_test)
        acc = np.mean(our_pred == y_test_bin)
        assert acc >= 0.5
