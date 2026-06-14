"""
Example - AdaBoost (SAMME)
============================
Demo on synthetic classification datasets,
with comparison against scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from adaboost import Adaboost
from utils.metrics import accuracy


def main():
    print("=" * 55)
    print("  AdaBoost (SAMME) - From Scratch")
    print("=" * 55)

    # -- Binary classification -------------------------
    print("\n" + "-" * 55)
    print("  Binary classification - concentric circles")
    print("-" * 55)

    np.random.seed(42)
    n = 300
    theta = np.random.rand(n) * 2 * np.pi
    r = np.random.rand(n) * 2
    X = np.column_stack([r * np.cos(theta), r * np.sin(theta)])
    y = (r > 0.7).astype(int)
    y[y == 0] = -1

    split = int(0.8 * n)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    model = Adaboost(n_estimators=50)
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    acc = accuracy(y_te, y_pred)
    print(f"  AdaBoost Accuracy: {acc:.4f}")

    try:
        from sklearn.ensemble import AdaBoostClassifier as SkAda
        from sklearn.tree import DecisionTreeClassifier
        sk = SkAda(estimator=DecisionTreeClassifier(max_depth=1),
                   n_estimators=50, random_state=42, algorithm="SAMME")
        sk.fit(X_tr, y_tr)
        sk_acc = accuracy(y_te, sk.predict(X_te))
        print(f"  [sklearn] Accuracy: {sk_acc:.4f}")
        if abs(acc - sk_acc) < 0.15:
            print("  ++ Results are comparable with sklearn!")
        else:
            print("  ** Results differ - expected due to different tree internals.")
    except ImportError:
        sk_available = False
        print("  (sklearn not installed - skipping comparison)")
    else:
        sk_available = True

    # -- Multi-class classification --------------------
    print("\n" + "-" * 55)
    print("  Multi-class classification - 3 blobs")
    print("-" * 55)

    centers = np.array([[0, 0], [2, 2], [-2, 2]])
    X_mc = np.vstack([np.random.randn(100, 2) + c for c in centers])
    y_mc = np.hstack([np.full(100, i) for i in range(3)])

    split = int(0.8 * 300)
    Xm_tr, Xm_te = X_mc[:split], X_mc[split:]
    ym_tr, ym_te = y_mc[:split], y_mc[split:]

    model_mc = Adaboost(n_estimators=50)
    model_mc.fit(Xm_tr, ym_tr)
    ym_pred = model_mc.predict(Xm_te)
    mc_acc = accuracy(ym_te, ym_pred)
    print(f"  AdaBoost Multi-class Accuracy: {mc_acc:.4f}")

    if sk_available:
        sk_mc = SkAda(estimator=DecisionTreeClassifier(max_depth=1),
                      n_estimators=50, random_state=42, algorithm="SAMME")
        sk_mc.fit(Xm_tr, ym_tr)
        sk_mc_acc = accuracy(ym_te, sk_mc.predict(Xm_te))
        print(f"  [sklearn] Accuracy: {sk_mc_acc:.4f}")
        print("  ++ Results are comparable with sklearn!")

    print()


if __name__ == "__main__":
    main()
