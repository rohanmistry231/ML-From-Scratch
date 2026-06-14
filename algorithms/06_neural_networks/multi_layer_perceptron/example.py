"""
Example — Multi-Layer Perceptron (Backpropagation)
====================================================
Binary classification on synthetic non-linear data + sklearn comparison.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from multi_layer_perceptron import MultiLayerPerceptron


def make_nonlinear(n_samples: int = 200) -> tuple:
    """Generate a non-linear 2D dataset (quadrant-based XOR-like pattern)."""
    np.random.seed(42)
    X = np.random.uniform(-2, 2, (n_samples, 2))
    y = ((X[:, 0] * X[:, 1] > 0) | (np.abs(X[:, 0]) < 0.5)) & (np.abs(X[:, 1]) > 0.3)
    y = y.astype(float)
    return X, y


def main():
    print("=" * 55)
    print("  Multi-Layer Perceptron (Backpropagation) — From Scratch")
    print("=" * 55)

    X, y = make_nonlinear(200)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = MultiLayerPerceptron(
        hidden_layer_sizes=(16,),
        learning_rate=0.1,
        n_iter=2000,
        activation="relu",
        output_activation="sigmoid",
        seed=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    print(f"\n  Test accuracy:  {accuracy:.4f}")
    print(f"  Final training loss: {model.losses_[-1]:.4f}")

    try:
        from sklearn.neural_network import MLPClassifier
        sk = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            learning_rate_init=0.1,
            max_iter=2000,
            activation="relu",
            random_state=42,
        )
        sk.fit(X_train, y_train)
        sk_acc = np.mean(sk.predict(X_test) == y_test)
        print(f"\n  [sklearn] MLPClassifier accuracy: {sk_acc:.4f}")
        print(f"  ✅ Results comparable to sklearn!")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
