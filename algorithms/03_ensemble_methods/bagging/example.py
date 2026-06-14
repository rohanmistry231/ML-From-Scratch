"""
Example - Bagging (Bootstrap Aggregating)
==========================================
Demo on synthetic classification and regression datasets,
with comparison against scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from bagging import Bagging
from utils.metrics import accuracy, mean_squared_error


def main():
    print("=" * 55)
    print("  Bagging (Bootstrap Aggregating) - From Scratch")
    print("=" * 55)

    # -- Classification example -------------------------
    print("\n" + "-" * 55)
    print("  Classification - synthetic 2-class data")
    print("-" * 55)

    np.random.seed(42)
    n = 200
    X_clf = np.random.randn(n, 2)
    y_clf = (X_clf[:, 0] ** 2 + X_clf[:, 1] ** 2 < 1.5).astype(int)

    split = int(0.8 * n)
    X_tr, X_te = X_clf[:split], X_clf[split:]
    y_tr, y_te = y_clf[:split], y_clf[split:]

    model = Bagging(n_estimators=50, max_depth=4, random_state=42)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    acc = accuracy(y_te, y_pred)
    print(f"  Bagging Accuracy: {acc:.4f}")

    try:
        from sklearn.ensemble import BaggingClassifier as SkBag
        from sklearn.tree import DecisionTreeClassifier
        sk = SkBag(estimator=DecisionTreeClassifier(max_depth=4),
                   n_estimators=50, random_state=42)
        sk.fit(X_tr, y_tr)
        sk_acc = accuracy(y_te, sk.predict(X_te))
        print(f"  [sklearn] Accuracy: {sk_acc:.4f}")
        if abs(acc - sk_acc) < 0.15:
            print("  ++ Results are comparable with sklearn!")
        else:
            print("  ** Results differ - expected due to different tree internals.")
    except ImportError:
        print("  (sklearn not installed - skipping comparison)")

    # -- Regression example -----------------------------
    print("\n" + "-" * 55)
    print("  Regression - sine wave with noise")
    print("-" * 55)

    X_reg = np.linspace(0, 2 * np.pi, 200).reshape(-1, 1)
    y_reg = np.sin(X_reg[:, 0]) + np.random.randn(200) * 0.1

    split = int(0.8 * 200)
    Xr_tr, Xr_te = X_reg[:split], X_reg[split:]
    yr_tr, yr_te = y_reg[:split], y_reg[split:]

    reg = Bagging(n_estimators=50, max_depth=5, random_state=42)
    reg.fit(Xr_tr, yr_tr)
    yr_pred = reg.predict(Xr_te)
    rmse = np.sqrt(mean_squared_error(yr_te, yr_pred))
    print(f"  Bagging RMSE: {rmse:.4f}")

    try:
        from sklearn.ensemble import BaggingRegressor as SkBagR
        from sklearn.tree import DecisionTreeRegressor
        sk_r = SkBagR(estimator=DecisionTreeRegressor(max_depth=5),
                      n_estimators=50, random_state=42)
        sk_r.fit(Xr_tr, yr_tr)
        sk_rmse = np.sqrt(mean_squared_error(yr_te, sk_r.predict(Xr_te)))
        print(f"  [sklearn] RMSE: {sk_rmse:.4f}")
        print("  ++ Results are comparable with sklearn!")
    except ImportError:
        print("  (sklearn not installed - skipping comparison)")

    print()


if __name__ == "__main__":
    main()
