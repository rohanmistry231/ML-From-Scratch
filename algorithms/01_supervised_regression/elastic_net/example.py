"""
Example — Elastic Net Regression
==================================
Shows the L1+L2 blend: feature selection + stability on correlated features.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from elastic_net import ElasticNet


def main():
    print("=" * 55)
    print("  Elastic Net Regression — From Scratch")
    print("=" * 55)

    # ── Data with correlated + irrelevant features ───
    np.random.seed(42)
    n = 200
    x1 = np.random.randn(n)
    x2 = x1 + np.random.randn(n) * 0.1   # highly correlated with x1
    x3 = np.random.randn(n)                # relevant
    x4 = np.random.randn(n)                # noise
    x5 = np.random.randn(n)                # noise
    x6 = np.random.randn(n)                # noise

    X = np.column_stack([x1, x2, x3, x4, x5, x6])
    y = 2.0 * x1 + 2.0 * x2 + 3.0 * x3 + np.random.randn(n) * 0.5

    X_train, X_test = X[:160], X[160:]
    y_train, y_test = y[:160], y[160:]

    print(f"\n  True weights: [2, 2, 3, 0, 0, 0]")
    print(f"  Features 0 & 1 are correlated. Features 3-5 are noise.")

    # ── Compare: Lasso vs Ridge vs Elastic Net ───────
    print(f"\n  Comparing regularization strategies:")
    print(f"  {'Method':<20} {'Non-zero':<10} {'Coefficients':<45} {'MSE'}")
    print(f"  {'─'*85}")

    # Pure Lasso (l1_ratio=1)
    m1 = ElasticNet(alpha=0.1, l1_ratio=1.0, n_iterations=5000)
    m1.fit(X_train, y_train)
    p1 = m1.predict(X_test)
    mse1 = np.mean((y_test - p1) ** 2)
    c1 = ", ".join(f"{c:6.3f}" for c in m1.coef_)
    print(f"  {'Lasso (l1=1.0)':<20} {m1.n_nonzero_coefs_:<10d} [{c1}]  {mse1:.4f}")

    # Pure Ridge (l1_ratio=0)
    m2 = ElasticNet(alpha=0.1, l1_ratio=0.001, n_iterations=5000)
    m2.fit(X_train, y_train)
    p2 = m2.predict(X_test)
    mse2 = np.mean((y_test - p2) ** 2)
    c2 = ", ".join(f"{c:6.3f}" for c in m2.coef_)
    print(f"  {'Ridge (l1≈0)':<20} {m2.n_nonzero_coefs_:<10d} [{c2}]  {mse2:.4f}")

    # Elastic Net (balanced)
    m3 = ElasticNet(alpha=0.1, l1_ratio=0.5, n_iterations=5000)
    m3.fit(X_train, y_train)
    p3 = m3.predict(X_test)
    mse3 = np.mean((y_test - p3) ** 2)
    c3 = ", ".join(f"{c:6.3f}" for c in m3.coef_)
    print(f"  {'ElasticNet (l1=0.5)':<20} {m3.n_nonzero_coefs_:<10d} [{c3}]  {mse3:.4f}")

    # ── Key insight ──────────────────────────────────
    print(f"\n  Key insights:")
    print(f"  • Lasso picks ONE of the correlated features and zeros the other")
    print(f"  • Ridge keeps all features (no sparsity)")
    print(f"  • Elastic Net keeps BOTH correlated features AND zeros out noise")
    print(f"  → Elastic Net = best of both worlds for this scenario")
    print()


if __name__ == "__main__":
    main()
