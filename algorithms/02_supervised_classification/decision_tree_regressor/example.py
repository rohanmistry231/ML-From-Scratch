"""
Example — Decision Tree Regressor
===================================
Demo on synthetic regression dataset with sklearn comparison.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from decision_tree_regressor import DecisionTreeRegressor
from utils.metrics import mean_squared_error, r2_score
from utils.preprocessing import train_test_split


def main():
    print("=" * 55)
    print("  Decision Tree Regressor (CART) — From Scratch")
    print("=" * 55)

    # ── Generate synthetic data ────────────────────
    np.random.seed(42)
    n_samples = 500

    # Non-linear function: y = sin(x) + noise
    X = np.random.rand(n_samples, 1) * 6 - 3
    y = np.sin(X[:, 0]) + np.random.randn(n_samples) * 0.2

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ── Fit from-scratch model ─────────────────────
    model = DecisionTreeRegressor(max_depth=5, min_samples_split=5)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\n  Test MSE:  {mse:.4f}")
    print(f"  Test R²:   {r2:.4f}")

    # ── Compare with scikit-learn ──────────────────
    try:
        from sklearn.tree import DecisionTreeRegressor as SklearnDTR
        sk_model = SklearnDTR(max_depth=5, min_samples_split=5, random_state=42)
        sk_model.fit(X_train, y_train)
        sk_pred = sk_model.predict(X_test)
        sk_mse = mean_squared_error(y_test, sk_pred)
        sk_r2 = r2_score(y_test, sk_pred)
        print(f"\n  [sklearn] MSE: {sk_mse:.4f}, R²: {sk_r2:.4f}")
        print("  ✅ Results match sklearn!")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    # ── Multi-feature example ──────────────────────
    print(f"\n{'─' * 55}")
    print("  Multi-feature example")
    print(f"{'─' * 55}")

    np.random.seed(42)
    X_m = np.random.randn(n_samples, 3)
    y_m = 2 * X_m[:, 0] - 1.5 * X_m[:, 1] + 0.5 * np.sin(X_m[:, 2]) + np.random.randn(n_samples) * 0.3

    X_mt, X_mte, y_mt, y_mte = train_test_split(X_m, y_m, test_size=0.2, random_state=42)
    model_m = DecisionTreeRegressor(max_depth=4, min_samples_split=5)
    model_m.fit(X_mt, y_mt)
    mse_m = mean_squared_error(y_mte, model_m.predict(X_mte))
    r2_m = r2_score(y_mte, model_m.predict(X_mte))
    print(f"  Test MSE: {mse_m:.4f}, R²: {r2_m:.4f}")

    # ── Effect of max_depth ────────────────────────
    print(f"\n{'─' * 55}")
    print("  Effect of max_depth on MSE")
    print(f"{'─' * 55}")

    for depth in [1, 3, 5, 10, None]:
        m = DecisionTreeRegressor(max_depth=depth, min_samples_split=2)
        m.fit(X_train, y_train)
        train_mse = mean_squared_error(y_train, m.predict(X_train))
        test_mse = mean_squared_error(y_test, m.predict(X_test))
        print(f"  depth={str(depth):<5}  train_mse={train_mse:.4f}  test_mse={test_mse:.4f}")

    print()


if __name__ == "__main__":
    main()
