"""
Example — K-Means Clustering
============================================================
Demo on synthetic blobs + comparison with scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from k_means import KMeans
from utils.metrics import accuracy


def main():
    print("=" * 55)
    print("  K-Means Clustering — From Scratch")
    print("=" * 55)

    # ── Generate synthetic data ──────────────────────
    np.random.seed(42)
    n_samples = 300

    # Three well-separated blobs
    X = np.vstack([
        np.random.randn(100, 2) + [0, 0],
        np.random.randn(100, 2) + [5, 0],
        np.random.randn(100, 2) + [2, 5],
    ])
    true_labels = np.repeat([0, 1, 2], 100)

    # ── Fit from-scratch model ───────────────────────
    model = KMeans(n_clusters=3, random_state=42)
    labels = model.fit_predict(X)

    print(f"\n  Number of clusters: {model.n_clusters}")
    print(f"  Converged in {model.n_iter_} iterations")
    print(f"  Inertia (SSE):      {model.inertia_:.2f}")
    print(f"  Centroids:\n{model.centroids_}")

    # ── Compare with scikit-learn ────────────────────
    try:
        from sklearn.cluster import KMeans as SklearnKMeans
        sk_model = SklearnKMeans(n_clusters=3, n_init=10, random_state=42)
        sk_labels = sk_model.fit_predict(X)

        # Align labels (cluster IDs may be permuted)
        from scipy.optimize import linear_sum_assignment
        from sklearn.metrics import adjusted_rand_score

        ari = adjusted_rand_score(true_labels, labels)
        sk_ari = adjusted_rand_score(true_labels, sk_labels)

        print(f"\n  [from-scratch]  ARI: {ari:.4f}")
        print(f"  [sklearn]       ARI: {sk_ari:.4f}")

        if abs(sk_model.inertia_ - model.inertia_) / sk_model.inertia_ < 0.1:
            print("  ✅ Inertia matches sklearn!")
        else:
            print(f"  ⚠️  Inertia differs: scratch={model.inertia_:.2f}, sklearn={sk_model.inertia_:.2f}")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
