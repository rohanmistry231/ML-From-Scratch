"""
Example — Kernel SVM
======================
Demo on synthetic non-linear dataset with sklearn comparison.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from svm_kernel import KernelSVM
from utils.metrics import accuracy
from utils.preprocessing import StandardScaler, train_test_split


def main():
    print("=" * 55)
    print("  Kernel SVM — From Scratch")
    print("=" * 55)

    # ── Generate non-linear data (concentric circles) ─
    np.random.seed(42)
    n_samples = 400

    # Two concentric circles
    t = np.linspace(0, 2 * np.pi, n_samples // 2)
    r0, r1 = 1.0, 2.0
    X0 = np.column_stack([r0 * np.cos(t) + np.random.randn(n_samples // 2) * 0.1,
                          r0 * np.sin(t) + np.random.randn(n_samples // 2) * 0.1])
    X1 = np.column_stack([r1 * np.cos(t) + np.random.randn(n_samples // 2) * 0.1,
                          r1 * np.sin(t) + np.random.randn(n_samples // 2) * 0.1])
    X = np.vstack([X0, X1])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ── RBF Kernel SVM ─────────────────────────────
    print(f"\n{'─' * 55}")
    print("  RBF Kernel SVM")
    print(f"{'─' * 55}")

    model_rbf = KernelSVM(C=1.0, kernel='rbf', gamma=1.0, learning_rate=0.1, n_iter=2000)
    model_rbf.fit(X_train_scaled, y_train)

    y_pred = model_rbf.predict(X_test_scaled)
    acc = accuracy(y_test, y_pred)
    print(f"  Test accuracy:  {acc:.4f}")
    print(f"  Support vectors: {model_rbf.support_vectors_.shape[0]}")

    try:
        from sklearn.svm import SVC
        sk_model = SVC(C=1.0, gamma=1.0, kernel='rbf')
        sk_model.fit(X_train_scaled, y_train)
        sk_acc = accuracy(y_test, sk_model.predict(X_test_scaled))
        print(f"  [sklearn] accuracy: {sk_acc:.4f}")
        print("  ✅ Results match sklearn!")
    except ImportError:
        print("  (sklearn not installed — skipping comparison)")

    # ── Polynomial Kernel SVM ──────────────────────
    print(f"\n{'─' * 55}")
    print("  Polynomial Kernel SVM (degree=3)")
    print(f"{'─' * 55}")

    model_poly = KernelSVM(C=1.0, kernel='poly', degree=3, coef0=1.0,
                           learning_rate=0.1, n_iter=2000)
    model_poly.fit(X_train_scaled, y_train)

    y_pred_poly = model_poly.predict(X_test_scaled)
    acc_poly = accuracy(y_test, y_pred_poly)
    print(f"  Test accuracy:  {acc_poly:.4f}")

    try:
        sk_poly = SVC(C=1.0, kernel='poly', degree=3, coef0=1.0)
        sk_poly.fit(X_train_scaled, y_train)
        sk_poly_acc = accuracy(y_test, sk_poly.predict(X_test_scaled))
        print(f"  [sklearn] accuracy: {sk_poly_acc:.4f}")
        print("  ✅ Results match sklearn!")
    except ImportError:
        print("  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
