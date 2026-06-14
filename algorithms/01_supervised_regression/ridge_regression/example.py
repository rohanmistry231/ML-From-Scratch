"""
Example — Ridge Regression
============================
Shows how L2 regularization prevents overfitting on collinear data.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from ridge_regression import RidgeRegression


def main():
    print("=" * 55)
    print("  Ridge Regression (L2) — From Scratch")
    print("=" * 55)

    # ── Collinear data: x2 ≈ x1 + noise ─────────────
    np.random.seed(42)
    n = 100
    x1 = np.random.randn(n)
    x2 = x1 + np.random.randn(n) * 0.01  # almost identical to x1
    X = np.column_stack([x1, x2])
    y = 3 * x1 + 2 * x2 + 1 + np.random.randn(n) * 0.5

    X_train, X_test = X[:80], X[80:]
    y_train, y_test = y[:80], y[80:]

    # ── Compare different alpha values ───────────────
    print(f"\n  True weights: [3, 2]  |  Intercept: 1")
    print(f"  Features are highly correlated (r ≈ 0.99)")
    print(f"\n  {'Alpha':<10} {'Coefs':<25} {'Test MSE':<12} {'Weight Norm'}")
    print(f"  {'─'*60}")

    for alpha in [0, 0.01, 0.1, 1.0, 10.0, 100.0]:
        model = RidgeRegression(alpha=alpha)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mse = np.mean((y_test - y_pred) ** 2)
        weight_norm = np.sqrt(np.sum(model.coef_ ** 2))

        coef_str = f"[{model.coef_[0]:7.2f}, {model.coef_[1]:7.2f}]"
        print(f"  {alpha:<10.2f} {coef_str:<25} {mse:<12.4f} {weight_norm:.4f}")

    # ── Key insight ──────────────────────────────────
    print(f"\n  Key insight:")
    print(f"  • α=0 (no regularization): weights are unstable/huge due to collinearity")
    print(f"  • α=1: weights are shrunk and stable, MSE stays good")
    print(f"  • α=100: weights are over-shrunk, model underfits")
    print()


if __name__ == "__main__":
    main()
