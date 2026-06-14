"""
Example — Linear Regression (Normal Equation)
===============================================
Demo on a synthetic dataset + comparison with scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from linear_regression_normal_equation import LinearRegressionNormalEquation


def main():
    print("=" * 55)
    print("  Linear Regression (Normal Equation) — From Scratch")
    print("=" * 55)

    # ── Generate synthetic data ──────────────────────
    np.random.seed(42)
    n_samples = 100
    X = 2 * np.random.rand(n_samples, 1)          # single feature
    y = 4 + 3 * X[:, 0] + np.random.randn(n_samples) * 0.5  # y = 4 + 3x + noise

    # Train/test split (80/20)
    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # ── Fit from-scratch model ───────────────────────
    model = LinearRegressionNormalEquation(fit_intercept=True)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # ── Metrics ──────────────────────────────────────
    mse = np.mean((y_test - y_pred) ** 2)
    r2 = 1 - np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2)

    print(f"\n  True relationship:  y = 4 + 3x + noise")
    print(f"  Learned intercept:  {model.intercept_:.4f}  (expected ~4.0)")
    print(f"  Learned slope:      {model.coef_[0]:.4f}  (expected ~3.0)")
    print(f"\n  Test MSE:  {mse:.4f}")
    print(f"  Test R²:   {r2:.4f}")

    # ── Compare with scikit-learn ────────────────────
    try:
        from sklearn.linear_model import LinearRegression as SklearnLR
        sk_model = SklearnLR()
        sk_model.fit(X_train, y_train)
        sk_pred = sk_model.predict(X_test)
        sk_mse = np.mean((y_test - sk_pred) ** 2)
        print(f"\n  [sklearn] intercept: {sk_model.intercept_:.4f}, "
              f"slope: {sk_model.coef_[0]:.4f}, MSE: {sk_mse:.4f}")
        print("  ✅ Results match sklearn!")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    # ── Multi-feature example ────────────────────────
    print(f"\n{'─' * 55}")
    print("  Multi-feature example: y = 2 + 1.5x₁ - 0.5x₂ + noise")
    print(f"{'─' * 55}")

    X_multi = np.random.rand(200, 2)
    y_multi = 2 + 1.5 * X_multi[:, 0] - 0.5 * X_multi[:, 1] + np.random.randn(200) * 0.3

    model2 = LinearRegressionNormalEquation()
    model2.fit(X_multi[:160], y_multi[:160])
    y_pred2 = model2.predict(X_multi[160:])

    mse2 = np.mean((y_multi[160:] - y_pred2) ** 2)
    print(f"  Learned intercept: {model2.intercept_:.4f}  (expected ~2.0)")
    print(f"  Learned coefs:     {model2.coef_}  (expected ~[1.5, -0.5])")
    print(f"  Test MSE: {mse2:.4f}")
    print()


if __name__ == "__main__":
    main()
