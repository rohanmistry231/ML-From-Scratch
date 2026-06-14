"""
Example — DBSCAN
============================================================
Demo on synthetic moons dataset + comparison with scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from dbscan import Dbscan


def main():
    print("=" * 55)
    print("  DBSCAN — From Scratch")
    print("=" * 55)

    # ── Generate synthetic data ──────────────────────
    np.random.seed(42)

    # Two interleaving half-moons
    n_samples = 200
    t = np.linspace(0, np.pi, n_samples // 2)
    moon1 = np.column_stack([np.cos(t), np.sin(t)]) + np.random.randn(n_samples // 2, 2) * 0.1
    moon2 = np.column_stack([1 - np.cos(t), -np.sin(t) + 0.5]) + np.random.randn(n_samples // 2, 2) * 0.1
    X = np.vstack([moon1, moon2])

    # ── Fit from-scratch DBSCAN ──────────────────────
    model = Dbscan(eps=0.3, min_samples=5)
    labels = model.fit_predict(X)

    n_clusters = len(set(labels) - {-1})
    n_noise = np.sum(labels == -1)
    print(f"\n  eps: {model.eps}")
    print(f"  min_samples: {model.min_samples}")
    print(f"  Number of clusters found: {n_clusters}")
    print(f"  Noise points: {n_noise}")

    # ── Compare with scikit-learn ────────────────────
    try:
        from sklearn.cluster import DBSCAN as SklearnDBSCAN
        from sklearn.metrics import adjusted_rand_score

        sk_model = SklearnDBSCAN(eps=0.3, min_samples=5)
        sk_labels = sk_model.fit_predict(X)

        sk_n_clusters = len(set(sk_labels) - {-1})
        sk_n_noise = np.sum(sk_labels == -1)

        print(f"\n  [sklearn] clusters: {sk_n_clusters}, noise: {sk_n_noise}")

        # Compare labels (aligning if possible)
        if n_clusters == sk_n_clusters:
            ari = adjusted_rand_score(labels, sk_labels)
            print(f"  ARI vs sklearn: {ari:.4f}")
            if ari > 0.9:
                print("  ✅ DBSCAN matches sklearn!")
        else:
            print(f"  ⚠️  Different cluster counts")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
