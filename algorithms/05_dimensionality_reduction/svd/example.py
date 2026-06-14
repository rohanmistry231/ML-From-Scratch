"""
Example — Singular Value Decomposition (SVD)
=============================================
Demo on synthetic data + comparison with scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from svd import SVD


def main():
    print("=" * 55)
    print("  SVD Dimensionality Reduction — From Scratch")
    print("=" * 55)

    np.random.seed(42)
    n, m = 200, 10
    X = np.random.randn(n, m)
    X = X @ np.diag([5, 4, 3, 2, 1, 0.5, 0.3, 0.1, 0.05, 0.01])

    svd = SVD(n_components=3)
    X_reduced = svd.fit_transform(X)

    print(f"\n  Input shape: {X.shape}")
    print(f"  Reduced shape: {X_reduced.shape}")
    print(f"  Top-3 singular values: {np.round(svd.S, 4)}")
    print(f"  Explained variance ratio: {np.round(svd.explained_variance_ratio_, 4)}")
    print(f"  Cumulative: {np.sum(svd.explained_variance_ratio_):.4f}")

    recon = X_reduced @ svd.Vt
    error = np.mean((X - recon) ** 2)
    print(f"  Reconstruction error (top-3): {error:.4f}")

    try:
        from sklearn.decomposition import TruncatedSVD
        sk_svd = TruncatedSVD(n_components=3, random_state=42)
        sk_X = sk_svd.fit_transform(X)
        corr = np.corrcoef(X_reduced.T, sk_X.T)[:3, 3:].diagonal()
        print(f"\n  [sklearn] Explained variance ratio: {np.round(sk_svd.explained_variance_ratio_, 4)}")
        print(f"  Projection correlation with sklearn: {np.round(corr, 4)}")
        if np.allclose(np.abs(X_reduced), np.abs(sk_X), atol=1e-2):
            print("  ✅ Results match sklearn (up to sign)!")
        else:
            print("  ⚠️  Results differ slightly")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
