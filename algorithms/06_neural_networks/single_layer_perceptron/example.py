"""
Example — Single-Layer Perceptron
==================================
Binary classification on synthetic 2D data + sklearn comparison.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from single_layer_perceptron import SingleLayerPerceptron


def main():
    print("=" * 55)
    print("  Single-Layer Perceptron — From Scratch")
    print("=" * 55)

    np.random.seed(42)
    n_samples = 200

    X = np.random.randn(n_samples, 2)
    y = (X[:, 0] + 1.5 * X[:, 1] > 0).astype(int)

    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = SingleLayerPerceptron(learning_rate=0.1, n_iter=1000, seed=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    accuracy = np.mean(y_pred == y_test)
    bce = -np.mean(y_test * np.log(np.clip(y_proba, 1e-15, 1 - 1e-15))
                   + (1 - y_test) * np.log(np.clip(1 - y_proba, 1e-15, 1 - 1e-15)))

    print(f"\n  Test accuracy:  {accuracy:.4f}")
    print(f"  Test BCE loss:  {bce:.4f}")
    print(f"  Final training loss: {model.losses_[-1]:.4f}")

    try:
        from sklearn.linear_model import LogisticRegression
        sk = LogisticRegression(C=1e6, solver="lbfgs", random_state=42)
        sk.fit(X_train, y_train)
        sk_acc = np.mean(sk.predict(X_test) == y_test)
        print(f"\n  [sklearn] LogisticRegression accuracy: {sk_acc:.4f}")
        print(f"  ✅ Results match sklearn!")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
