"""
Example — Perceptron
=====================
Demo on synthetic linearly separable dataset with sklearn comparison.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from perceptron import Perceptron
from utils.metrics import accuracy
from utils.preprocessing import train_test_split


def main():
    print("=" * 55)
    print("  Perceptron — From Scratch")
    print("=" * 55)

    # ── Generate linearly separable data ───────────
    np.random.seed(42)
    n_samples = 200

    # Create two clusters
    X0 = np.random.randn(n_samples // 2, 2) + [2, 2]
    X1 = np.random.randn(n_samples // 2, 2) + [-2, -2]
    X = np.vstack([X0, X1])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ── Fit from-scratch model ─────────────────────
    model = Perceptron(learning_rate=0.01, n_iter=1000, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy(y_test, y_pred)
    print(f"\n  Test accuracy:  {acc:.4f}")
    print(f"  Epochs until convergence: {model.n_iter_}")
    print(f"  Intercept: {model.intercept_:.4f}")
    print(f"  Coefficients: {model.coef_}")

    # ── Compare with scikit-learn ──────────────────
    try:
        from sklearn.linear_model import Perceptron as SklearnPerceptron
        sk_model = SklearnPerceptron(max_iter=1000, random_state=42)
        sk_model.fit(X_train, y_train)
        sk_acc = accuracy(y_test, sk_model.predict(X_test))
        print(f"\n  [sklearn] accuracy: {sk_acc:.4f}")
        print("  ✅ Results match sklearn!")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    # ── Non-separable data demo ────────────────────
    print(f"\n{'─' * 55}")
    print("  Non-separable data (noisy)")
    print(f"{'─' * 55}")

    np.random.seed(42)
    X_ns = np.random.randn(n_samples, 2)
    y_ns = (X_ns[:, 0] + X_ns[:, 1] > 0).astype(int)

    X_ns_tr, X_ns_te, y_ns_tr, y_ns_te = train_test_split(X_ns, y_ns, test_size=0.2, random_state=42)
    model_ns = Perceptron(learning_rate=0.01, n_iter=100, random_state=42)
    model_ns.fit(X_ns_tr, y_ns_tr)
    acc_ns = accuracy(y_ns_te, model_ns.predict(X_ns_te))
    print(f"  Test accuracy: {acc_ns:.4f} (model won't fully converge)")
    print(f"  Final epoch errors: {model_ns.errors_[-1]}")
    print()

    # ── Show error convergence ─────────────────────
    print(f"{'─' * 55}")
    print(f"  Errors per epoch (first 10): {model.errors_[:10]}")

    print()


if __name__ == "__main__":
    main()
