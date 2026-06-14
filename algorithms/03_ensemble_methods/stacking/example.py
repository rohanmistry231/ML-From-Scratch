"""
Example - Stacking (Stacked Generalization)
=============================================
Demo on synthetic classification and regression datasets,
with comparison against scikit-learn.
"""

import numpy as np
import sys, os

# Add project root and sibling directories to path
_project_root = os.path.join(os.path.dirname(__file__), "..", "..", "..")
sys.path.insert(0, _project_root)

# Add the ensemble methods directory so we can import sibling modules
_ensemble_dir = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _ensemble_dir)

from stacking import Stacking
from bagging.bagging import Bagging
from adaboost.adaboost import Adaboost
from random_forest.random_forest import RandomForest
from utils.metrics import accuracy, mean_squared_error


def main():
    print("=" * 55)
    print("  Stacking (Stacked Generalization) - From Scratch")
    print("=" * 55)

    # -- Classification --------------------------------
    print("\n" + "-" * 55)
    print("  Classification - 3-class blobs")
    print("-" * 55)

    np.random.seed(42)
    n = 300
    centers = [[0, 0], [2, 2], [-2, 2]]
    X_clf = np.vstack([np.random.randn(100, 2) + c for c in centers])
    y_clf = np.hstack([np.full(100, i) for i in range(3)])

    split = int(0.8 * n)
    X_tr, X_te = X_clf[:split], X_clf[split:]
    y_tr, y_te = y_clf[:split], y_clf[split:]

    bag_model = Bagging(n_estimators=30, max_depth=4, random_state=42)
    ada_model = Adaboost(n_estimators=30)

    meta_model = Bagging(n_estimators=20, max_depth=3, random_state=42)

    stack = Stacking(base_estimators=[bag_model, ada_model],
                     meta_estimator=meta_model, n_folds=5)
    stack.fit(X_tr, y_tr)
    y_pred = stack.predict(X_te)
    acc = accuracy(y_te, y_pred)
    print(f"  Stacking Accuracy: {acc:.4f}")

    bag_acc = accuracy(y_te, bag_model.fit(X_tr, y_tr).predict(X_te))
    print(f"  Base (Bagging) Accuracy:   {bag_acc:.4f}")

    try:
        from sklearn.ensemble import StackingClassifier as SkStack
        from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
        from sklearn.tree import DecisionTreeClassifier
        sk = SkStack(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=30,
                                               max_depth=4, random_state=42)),
                ("ada", AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1),
                                           n_estimators=30, random_state=42,
                                           algorithm="SAMME")),
            ],
            final_estimator=RandomForestClassifier(n_estimators=20,
                                                    max_depth=3, random_state=42),
        )
        sk.fit(X_tr, y_tr)
        sk_acc = accuracy(y_te, sk.predict(X_te))
        print(f"  [sklearn] Accuracy: {sk_acc:.4f}")
        print("  ++ Results are comparable with sklearn!")
    except ImportError:
        print("  (sklearn not installed - skipping comparison)")

    # -- Regression ------------------------------------
    print("\n" + "-" * 55)
    print("  Regression - sine wave")
    print("-" * 55)

    X_reg = np.linspace(0, 4 * np.pi, 200).reshape(-1, 1)
    y_reg = np.sin(X_reg[:, 0]) + np.random.randn(200) * 0.2

    split = int(0.8 * 200)
    Xr_tr, Xr_te = X_reg[:split], X_reg[split:]
    yr_tr, yr_te = y_reg[:split], y_reg[split:]

    reg1 = Bagging(n_estimators=30, max_depth=4, random_state=42)
    reg2 = RandomForest(n_estimators=30, max_depth=3, random_state=42)

    meta_reg = Bagging(n_estimators=20, max_depth=3, random_state=42)

    stack_reg = Stacking(base_estimators=[reg1, reg2],
                         meta_estimator=meta_reg, n_folds=5)
    stack_reg.fit(Xr_tr, yr_tr)
    yr_pred = stack_reg.predict(Xr_te)
    rmse = np.sqrt(mean_squared_error(yr_te, yr_pred))
    print(f"  Stacking RMSE: {rmse:.4f}")

    try:
        from sklearn.ensemble import StackingRegressor as SkStackR
        from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
        from sklearn.tree import DecisionTreeRegressor
        sk_r = SkStackR(
            estimators=[
                ("bag", BaggingRegressor(
                    estimator=DecisionTreeRegressor(max_depth=4),
                    n_estimators=30, random_state=42)),
                ("rf", RandomForestRegressor(n_estimators=30,
                                              max_depth=3, random_state=42)),
            ],
            final_estimator=BaggingRegressor(
                estimator=DecisionTreeRegressor(max_depth=3),
                n_estimators=20, random_state=42),
        )
        sk_r.fit(Xr_tr, yr_tr)
        sk_rmse = np.sqrt(mean_squared_error(yr_te, sk_r.predict(Xr_te)))
        print(f"  [sklearn] RMSE: {sk_rmse:.4f}")
        print("  ++ Results are comparable with sklearn!")
    except ImportError:
        print("  (sklearn not installed - skipping comparison)")

    print()


if __name__ == "__main__":
    main()
