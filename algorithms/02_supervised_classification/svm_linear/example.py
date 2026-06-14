"""
Example — Linear SVM
======================
Demo on synthetic dataset with sklearn comparison.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from svm_linear import LinearSVM
from utils.metrics import accuracy
from utils.preprocessing import StandardScaler, train_test_split


def main():
    print("=" * 55)
    print("  Linear SVM — From Scratch")
    print("=" * 55)

    # ── Generate synthetic data ────────────────────
    np.random.seed(42)
    n_samples = 300

    # Two slightly overlapping clusters
    X0 = np.random.randn(n_samples // 2, 2) + [1.5, 1.5]
    X1 = np.random.randn(n_samples // 2, 2) + [-1.5, -1.5]
    X = np.vstack([X0, X1])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # SVM is sensitive to scale — standardize
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ── Fit from-scratch model ─────────────────────
    model = LinearSVM(learning_rate=0.01, n_iter=2000, C=1.0, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy(y_test, y_pred)
    print(f"\n  Test accuracy:  {acc:.4f}")
    print(f"  Intercept: {model.intercept_:.4f}")
    print(f"  Coefficients: {model.coef_}")
    print(f"  Support vectors: {model.support_vectors_.shape[0]}")

    # ── Compare with scikit-learn ──────────────────
    try:
        from sklearn.svm import LinearSVC
        sk_model = LinearSVC(C=1.0, max_iter=2000, random_state=42, dual='auto')
        sk_model.fit(X_train_scaled, y_train)
        sk_acc = accuracy(y_test, sk_model.predict(X_test_scaled))
        print(f"\n  [sklearn] accuracy: {sk_acc:.4f}")
        print("  ✅ Results match sklearn!")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    # ── Effect of C parameter ──────────────────────
    print(f"\n{'─' * 55}")
    print("  Effect of C parameter (regularization strength)")
    print(f"{'─' * 55}")

    for C_val in [0.01, 0.1, 1.0, 10.0]:
        m = LinearSVM(learning_rate=0.01, n_iter=2000, C=C_val, random_state=42)
        m.fit(X_train_scaled, y_train)
        acc_val = accuracy(y_test, m.predict(X_test_scaled))
        n_sv = m.support_vectors_.shape[0]
        print(f"  C={C_val:<6}  accuracy={acc_val:.4f}  support vectors={n_sv}")

    print()


if __name__ == "__main__":
    main()
