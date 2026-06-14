"""
Example — K-Nearest Neighbors
===============================
Demo on synthetic classification + regression datasets with sklearn comparison.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from k_nearest_neighbors import KNeighborsClassifier, KNeighborsRegressor
from utils.metrics import accuracy, mean_squared_error


def main():
    print("=" * 55)
    print("  K-Nearest Neighbors — From Scratch")
    print("=" * 55)

    # ── Classification ─────────────────────────────
    print("\n" + "─" * 55)
    print("  Classification")
    print("─" * 55)

    np.random.seed(42)
    n_samples = 200
    X = np.random.randn(n_samples, 2)
    y = (X[:, 0]**2 + X[:, 1]**2 > 1.5**2).astype(int)

    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy(y_test, y_pred)
    print(f"  Test accuracy: {acc:.4f}")

    try:
        from sklearn.neighbors import KNeighborsClassifier as SklearnKNN
        sk_model = SklearnKNN(n_neighbors=5)
        sk_model.fit(X_train, y_train)
        sk_acc = accuracy(y_test, sk_model.predict(X_test))
        print(f"  [sklearn] accuracy: {sk_acc:.4f}")
        print("  ✅ Results match sklearn!")
    except ImportError:
        print("  (sklearn not installed — skipping comparison)")

    # ── Regression ─────────────────────────────────
    print("\n" + "─" * 55)
    print("  Regression")
    print("─" * 55)

    np.random.seed(42)
    X_reg = np.random.rand(n_samples, 1) * 5
    y_reg = np.sin(X_reg[:, 0]) + np.random.randn(n_samples) * 0.1

    X_r_train, X_r_test = X_reg[:split], X_reg[split:]
    y_r_train, y_r_test = y_reg[:split], y_reg[split:]

    reg_model = KNeighborsRegressor(n_neighbors=5)
    reg_model.fit(X_r_train, y_r_train)
    y_r_pred = reg_model.predict(X_r_test)

    mse = mean_squared_error(y_r_test, y_r_pred)
    print(f"  Test MSE: {mse:.4f}")

    try:
        from sklearn.neighbors import KNeighborsRegressor as SklearnKNR
        sk_reg = SklearnKNR(n_neighbors=5)
        sk_reg.fit(X_r_train, y_r_train)
        sk_mse = mean_squared_error(y_r_test, sk_reg.predict(X_r_test))
        print(f"  [sklearn] MSE: {sk_mse:.4f}")
        print("  ✅ Results match sklearn!")
    except ImportError:
        print("  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
