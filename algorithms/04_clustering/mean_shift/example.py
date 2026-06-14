"""
Example — Mean Shift Clustering
============================================================
Demo on synthetic blobs + comparison with scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from mean_shift import MeanShift


def main():
    print("=" * 55)
    print("  Mean Shift Clustering — From Scratch")
    print("=" * 55)

    # ── Generate synthetic data ──────────────────────
    np.random.seed(42)
    n_samples = 150

    # Three blobs
    X = np.vstack([
        np.random.randn(50, 2) + [0, 0],
        np.random.randn(50, 2) + [4, 0],
        np.random.randn(50, 2) + [2, 4],
    ])
    true_labels = np.repeat([0, 1, 2], 50)

    # ── Fit from-scratch model ───────────────────────
    model = MeanShift(bandwidth=1.5, random_state=42)
    labels = model.fit_predict(X)

    n_clusters = len(model.cluster_centers_)
    print(f"\n  Estimated bandwidth: {model.bandwidth:.4f}")
    print(f"  Number of clusters found: {n_clusters}")
    print(f"  Cluster centers:\n{model.cluster_centers_}")

    # ── Compare with scikit-learn ────────────────────
    try:
        from sklearn.cluster import MeanShift as SklearnMeanShift
        from sklearn.metrics import adjusted_rand_score

        sk_model = SklearnMeanShift(bandwidth=1.5)
        sk_labels = sk_model.fit_predict(X)

        ari = adjusted_rand_score(true_labels, labels)
        sk_ari = adjusted_rand_score(true_labels, sk_labels)

        print(f"\n  [from-scratch]  ARI: {ari:.4f}")
        print(f"  [sklearn]       ARI: {sk_ari:.4f}")

        if abs(ari - sk_ari) < 0.15:
            print("  ✅ Mean Shift matches sklearn!")
        else:
            print(f"  ⚠️  ARI differs")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
