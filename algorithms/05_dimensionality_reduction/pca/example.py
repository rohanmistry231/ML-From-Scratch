"""
Example — Principal Component Analysis (PCA)
==============================================
Demo on synthetic data + comparison with scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from pca import PCA


def main():
    print("=" * 55)
    print("  Principal Component Analysis (PCA) — From Scratch")
    print("=" * 55)

    np.random.seed(42)
    n = 300
    X = np.random.multivariate_normal(
        mean=[0, 0, 0],
        cov=[[4.0, 3.0, 0.1],
             [3.0, 4.0, 0.1],
             [0.1, 0.1, 0.5]],
        size=n,
    )

    pca = PCA(n_components=2)
    X_reduced = pca.fit_transform(X)

    print(f"\n  Input shape: {X.shape}")
    print(f"  Reduced shape: {X_reduced.shape}")
    print(f"  Explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"  Cumulative: {np.sum(pca.explained_variance_ratio_):.4f}")

    try:
        from sklearn.decomposition import PCA as SklearnPCA
        sk_pca = SklearnPCA(n_components=2)
        sk_X = sk_pca.fit_transform(X)
        corr = np.corrcoef(X_reduced.T, sk_X.T)[:2, 2:].diagonal()
        print(f"\n  [sklearn] Explained variance ratio: {sk_pca.explained_variance_ratio_}")
        print(f"  Projection correlation with sklearn: {corr}")
        if np.allclose(np.abs(X_reduced), np.abs(sk_X), atol=1e-2):
            print("  ✅ Results match sklearn (up to sign)!")
        else:
            print("  ⚠️  Results differ slightly (sign / numerical tolerance)")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
