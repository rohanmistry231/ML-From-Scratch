"""
Example — Hierarchical / Agglomerative Clustering
============================================================
Demo on synthetic blobs + comparison with scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from hierarchical_clustering import HierarchicalClustering


def main():
    print("=" * 55)
    print("  Hierarchical / Agglomerative Clustering — From Scratch")
    print("=" * 55)

    # ── Generate synthetic data ──────────────────────
    np.random.seed(42)
    n_samples = 150

    # Three well-separated blobs
    X = np.vstack([
        np.random.randn(50, 2) + [0, 0],
        np.random.randn(50, 2) + [5, 0],
        np.random.randn(50, 2) + [2, 5],
    ])
    true_labels = np.repeat([0, 1, 2], 50)

    # ── Fit from-scratch model (single linkage) ──────
    print("\n  --- Single Linkage ---")
    model_single = HierarchicalClustering(n_clusters=3, linkage="single")
    labels_single = model_single.fit_predict(X)

    # ── Fit from-scratch model (complete linkage) ────
    print("\n  --- Complete Linkage ---")
    model_complete = HierarchicalClustering(n_clusters=3, linkage="complete")
    labels_complete = model_complete.fit_predict(X)

    # ── Fit from-scratch model (average linkage) ─────
    print("\n  --- Average Linkage ---")
    model_avg = HierarchicalClustering(n_clusters=3, linkage="average")
    labels_avg = model_avg.fit_predict(X)

    # ── Compare with scikit-learn ────────────────────
    try:
        from sklearn.cluster import AgglomerativeClustering as SklearnAgg
        from sklearn.metrics import adjusted_rand_score

        ari_single = adjusted_rand_score(true_labels, labels_single)
        ari_complete = adjusted_rand_score(true_labels, labels_complete)
        ari_avg = adjusted_rand_score(true_labels, labels_avg)
        print(f"  ARI (single linkage):   {ari_single:.4f}")
        print(f"  ARI (complete linkage): {ari_complete:.4f}")
        print(f"  ARI (average linkage):  {ari_avg:.4f}")

        sk_single = SklearnAgg(n_clusters=3, linkage="single")
        sk_labels = sk_single.fit_predict(X)
        sk_ari = adjusted_rand_score(true_labels, sk_labels)
        print(f"\n  [sklearn single] ARI: {sk_ari:.4f}")

        sk_complete = SklearnAgg(n_clusters=3, linkage="complete")
        sk_labels_c = sk_complete.fit_predict(X)
        sk_ari_c = adjusted_rand_score(true_labels, sk_labels_c)
        print(f"  [sklearn complete] ARI: {sk_ari_c:.4f}")

        sk_avg = SklearnAgg(n_clusters=3, linkage="average")
        sk_labels_a = sk_avg.fit_predict(X)
        sk_ari_a = adjusted_rand_score(true_labels, sk_labels_a)
        print(f"  [sklearn average] ARI: {sk_ari_a:.4f}")

        if abs(ari_single - sk_ari) < 0.1:
            print("  ✅ Single linkage matches sklearn!")
        if abs(ari_complete - sk_ari_c) < 0.1:
            print("  ✅ Complete linkage matches sklearn!")
        if abs(ari_avg - sk_ari_a) < 0.1:
            print("  ✅ Average linkage matches sklearn!")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
