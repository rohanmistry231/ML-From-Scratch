"""
Example — t-Distributed Stochastic Neighbor Embedding (t-SNE)
==============================================================
Demo on synthetic data + comparison with scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from tsne import TSNE


def main():
    print("=" * 55)
    print("  t-SNE — From Scratch")
    print("=" * 55)

    np.random.seed(42)
    n_per_cluster = 50
    centers = [[-5, -5, 0], [0, 5, 0], [5, -5, 0]]
    X_list, y_list = [], []
    for i, center in enumerate(centers):
        X_list.append(
            np.random.randn(n_per_cluster, 3) * 0.8 + np.array(center)
        )
        y_list.append(np.full(n_per_cluster, i))
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    print(f"\n  Data shape: {X.shape}")

    print("  Running t-SNE (may take a few seconds)...")
    tsne = TSNE(n_components=2, perplexity=30.0, learning_rate=200.0, n_iter=500)
    X_embedded = tsne.fit_transform(X)

    print(f"  Embedded shape: {X_embedded.shape}")

    intra_dists = []
    inter_dists = []
    for i in range(len(X_embedded)):
        for j in range(i + 1, len(X_embedded)):
            d = np.linalg.norm(X_embedded[i] - X_embedded[j])
            if y[i] == y[j]:
                intra_dists.append(d)
            else:
                inter_dists.append(d)
    ratio = np.mean(intra_dists) / (np.mean(inter_dists) + 1e-12)
    print(f"  Intra/inter distance ratio: {ratio:.4f}  (lower = better clustering)")

    try:
        from sklearn.manifold import TSNE as SklearnTSNE
        sk_tsne = SklearnTSNE(
            n_components=2, perplexity=30.0, learning_rate=200.0,
            n_iter=500, random_state=42, init="random",
        )
        sk_X = sk_tsne.fit_transform(X)

        from scipy.stats import spearmanr
        def pairwise_dist_matrix(Z):
            n = Z.shape[0]
            D = np.zeros((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    d = np.linalg.norm(Z[i] - Z[j])
                    D[i, j] = D[j, i] = d
            return D

        D_our = pairwise_dist_matrix(X_embedded)
        D_sk = pairwise_dist_matrix(sk_X)
        corr, _ = spearmanr(D_our.ravel(), D_sk.ravel())
        print(f"\n  [sklearn] Embedded shape: {sk_X.shape}")
        print(f"  Spearman correlation of distance matrices: {corr:.4f}")
        if corr > 0.7:
            print("  ✅ Distance structure correlates well with sklearn")
        else:
            print("  ⚠️  Moderate correlation (expected due to random init)")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
