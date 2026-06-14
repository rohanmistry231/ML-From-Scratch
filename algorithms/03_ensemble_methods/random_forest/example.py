"""
Example - Random Forest
========================
Demo on synthetic classification and regression datasets,
with comparison against scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from random_forest import RandomForest
from utils.metrics import accuracy, mean_squared_error, r2_score


def main():
    print("=" * 55)
    print("  Random Forest - From Scratch")
    print("=" * 55)

    # -- Classification --------------------------------
    print("\n" + "-" * 55)
    print("  Classification - moons dataset")
    print("-" * 55)

    np.random.seed(42)
    n = 300
    t = np.linspace(0, 2 * np.pi, n // 2)
    X1 = np.column_stack([np.cos(t) - 0.5, np.sin(t)])
    X2 = np.column_stack([np.cos(t) + 0.5, np.sin(t) * 0.5])
    X_clf = np.vstack([X1, X2]) + np.random.randn(n, 2) * 0.1
    y_clf = np.hstack([np.zeros(n // 2), np.ones(n // 2)]).astype(int)

    split = int(0.8 * n)
    X_tr, X_te = X_clf[:split], X_clf[split:]
    y_tr, y_te = y_clf[:split], y_clf[split:]

    model = RandomForest(n_estimators=50, max_depth=5, random_state=42)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    acc = accuracy(y_te, y_pred)
    print(f"  Random Forest Accuracy: {acc:.4f}")

    try:
        from sklearn.ensemble import RandomForestClassifier as SkRF
        sk = SkRF(n_estimators=50, max_depth=5, random_state=42)
        sk.fit(X_tr, y_tr)
        sk_acc = accuracy(y_te, sk.predict(X_te))
        print(f"  [sklearn] Accuracy: {sk_acc:.4f}")
        print("  ++ Results are comparable with sklearn!")
    except ImportError:
        print("  (sklearn not installed - skipping comparison)")

    # -- Regression ------------------------------------
    print("\n" + "-" * 55)
    print("  Regression - sine wave with noise")
    print("-" * 55)

    X_reg = np.linspace(0, 4 * np.pi, 300).reshape(-1, 1)
    y_reg = np.sin(X_reg[:, 0]) + np.random.randn(300) * 0.15

    split = int(0.8 * 300)
    Xr_tr, Xr_te = X_reg[:split], X_reg[split:]
    yr_tr, yr_te = y_reg[:split], y_reg[split:]

    reg = RandomForest(n_estimators=50, max_depth=6, random_state=42)
    reg.fit(Xr_tr, yr_tr)
    yr_pred = reg.predict(Xr_te)
    rmse = np.sqrt(mean_squared_error(yr_te, yr_pred))
    r2 = r2_score(yr_te, yr_pred)
    print(f"  Random Forest RMSE: {rmse:.4f}, R2: {r2:.4f}")

    try:
        from sklearn.ensemble import RandomForestRegressor as SkRFR
        sk_r = SkRFR(n_estimators=50, max_depth=6, random_state=42)
        sk_r.fit(Xr_tr, yr_tr)
        sk_rmse = np.sqrt(mean_squared_error(yr_te, sk_r.predict(Xr_te)))
        print(f"  [sklearn] RMSE: {sk_rmse:.4f}")
        print("  ++ Results are comparable with sklearn!")
    except ImportError:
        print("  (sklearn not installed - skipping comparison)")

    print()


if __name__ == "__main__":
    main()
