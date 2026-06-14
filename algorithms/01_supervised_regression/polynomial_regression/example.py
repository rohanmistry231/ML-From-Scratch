"""
Example — Polynomial Regression
=================================
Fits a quadratic curve to non-linear data.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from polynomial_regression import PolynomialRegression


def main():
    print("=" * 55)
    print("  Polynomial Regression — From Scratch")
    print("=" * 55)

    # ── Non-linear data: y = 0.5x² + x + 2 + noise ─
    np.random.seed(42)
    n = 150
    X = np.sort(np.random.uniform(-3, 3, n)).reshape(-1, 1)
    y = 0.5 * X[:, 0] ** 2 + X[:, 0] + 2 + np.random.randn(n) * 0.5

    X_train, X_test = X[:120], X[120:]
    y_train, y_test = y[:120], y[120:]

    # ── Fit different degrees ────────────────────────
    for degree in [1, 2, 3, 5]:
        model = PolynomialRegression(degree=degree)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mse = np.mean((y_test - y_pred) ** 2)
        r2 = 1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)

        print(f"\n  Degree {degree}:")
        print(f"    MSE: {mse:.4f} | R²: {r2:.4f}")
        print(f"    Weights: {np.round(model.weights_, 3)}")

    # ── Best fit should be degree 2 ─────────────────
    print(f"\n  True relationship: y = 0.5x² + x + 2 + noise")
    print(f"  Degree 2 should have the best R² without overfitting.")

    # ── Show overfitting with high degree ────────────
    print(f"\n{'─' * 55}")
    print("  Overfitting demo: degree=15 on 20 data points")
    print(f"{'─' * 55}")
    X_small = np.random.uniform(-2, 2, 20).reshape(-1, 1)
    y_small = X_small[:, 0] ** 2 + np.random.randn(20) * 0.3

    model_overfit = PolynomialRegression(degree=15)
    model_overfit.fit(X_small, y_small)

    train_pred = model_overfit.predict(X_small)
    train_mse = np.mean((y_small - train_pred) ** 2)

    X_val = np.random.uniform(-2, 2, 50).reshape(-1, 1)
    y_val = X_val[:, 0] ** 2 + np.random.randn(50) * 0.3
    val_pred = model_overfit.predict(X_val)
    val_mse = np.mean((y_val - val_pred) ** 2)

    print(f"  Train MSE: {train_mse:.4f} (looks great!)")
    print(f"  Val MSE:   {val_mse:.4f} (overfit — much worse)")
    print()


if __name__ == "__main__":
    main()
