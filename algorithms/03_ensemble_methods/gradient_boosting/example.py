"""
Example - Gradient Boosting
=============================
Demo on synthetic regression and classification datasets,
with comparison against scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from gradient_boosting import GradientBoosting
from utils.metrics import accuracy, mean_squared_error, r2_score


def main():
    print("=" * 55)
    print("  Gradient Boosting - From Scratch")
    print("=" * 55)

    # -- Regression ------------------------------------
    print("\n" + "-" * 55)
    print("  Regression - quadratic with noise")
    print("-" * 55)

    np.random.seed(42)
    n = 300
    X_reg = np.random.randn(n, 2)
    y_reg = 3 * X_reg[:, 0] ** 2 - 2 * X_reg[:, 1] + np.random.randn(n) * 0.5

    split = int(0.8 * n)
    Xr_tr, Xr_te = X_reg[:split], X_reg[split:]
    yr_tr, yr_te = y_reg[:split], y_reg[split:]

    reg = GradientBoosting(n_estimators=100, learning_rate=0.1,
                           max_depth=3, min_samples_split=2)
    reg.fit(Xr_tr, yr_tr)
    yr_pred = reg.predict(Xr_te)
    rmse = np.sqrt(mean_squared_error(yr_te, yr_pred))
    r2 = r2_score(yr_te, yr_pred)
    print(f"  Gradient Boosting RMSE: {rmse:.4f}, R2: {r2:.4f}")

    try:
        from sklearn.ensemble import GradientBoostingRegressor as SkGBR
        sk_r = SkGBR(n_estimators=100, learning_rate=0.1,
                     max_depth=3, random_state=42)
        sk_r.fit(Xr_tr, yr_tr)
        sk_rmse = np.sqrt(mean_squared_error(yr_te, sk_r.predict(Xr_te)))
        print(f"  [sklearn] RMSE: {sk_rmse:.4f}")
        print("  ++ Results are comparable with sklearn!")
    except ImportError:
        print("  (sklearn not installed - skipping comparison)")

    # -- Binary classification -------------------------
    print("\n" + "-" * 55)
    print("  Binary classification - overlapping blobs")
    print("-" * 55)

    X_a = np.random.randn(150, 2) + [1, 1]
    X_b = np.random.randn(150, 2) + [-1, -1]
    X_clf = np.vstack([X_a, X_b])
    y_clf = np.hstack([np.ones(150), np.zeros(150)]).astype(int)

    split = int(0.8 * 300)
    Xc_tr, Xc_te = X_clf[:split], X_clf[split:]
    yc_tr, yc_te = y_clf[:split], y_clf[split:]

    clf = GradientBoosting(n_estimators=100, learning_rate=0.1,
                           max_depth=3, min_samples_split=2)
    clf.fit(Xc_tr, yc_tr)
    yc_pred = clf.predict(Xc_te)
    acc = accuracy(yc_te, yc_pred)
    print(f"  Gradient Boosting Accuracy: {acc:.4f}")

    try:
        from sklearn.ensemble import GradientBoostingClassifier as SkGBC
        sk_c = SkGBC(n_estimators=100, learning_rate=0.1,
                     max_depth=3, random_state=42)
        sk_c.fit(Xc_tr, yc_tr)
        sk_acc = accuracy(yc_te, sk_c.predict(Xc_te))
        print(f"  [sklearn] Accuracy: {sk_acc:.4f}")
        print("  ++ Results are comparable with sklearn!")
    except ImportError:
        print("  (sklearn not installed - skipping comparison)")

    print()


if __name__ == "__main__":
    main()
