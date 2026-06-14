"""
Example — Linear Discriminant Analysis (LDA)
=============================================
Demo on synthetic data + comparison with scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from lda import LDA


def main():
    print("=" * 55)
    print("  Linear Discriminant Analysis (LDA) — From Scratch")
    print("=" * 55)

    np.random.seed(42)
    n_per_class = 100
    means = [[-3, -3], [0, 3], [4, -2]]
    cov = [[1.0, 0.3], [0.3, 1.0]]

    X_list, y_list = [], []
    for i, mean in enumerate(means):
        X_list.append(np.random.multivariate_normal(mean, cov, n_per_class))
        y_list.append(np.full(n_per_class, i))
    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    lda = LDA(n_components=2)
    X_proj = lda.fit_transform(X, y)

    print(f"\n  Input shape: {X.shape}")
    print(f"  Projected shape: {X_proj.shape}")
    print(f"  Projection matrix shape: {lda.W.shape}")

    separations = []
    for i, c1 in enumerate(lda.classes_):
        for c2 in lda.classes_[i + 1:]:
            mu1 = np.mean(X_proj[y == c1], axis=0)
            mu2 = np.mean(X_proj[y == c2], axis=0)
            separations.append(np.linalg.norm(mu1 - mu2))
    print(f"  Mean class separation in projection: {np.mean(separations):.4f}")

    try:
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as SklearnLDA
        sk_lda = SklearnLDA(n_components=2)
        sk_X = sk_lda.fit_transform(X, y)
        corr = np.corrcoef(X_proj.T, sk_X.T)[:2, 2:].diagonal()
        print(f"\n  [sklearn] Projection shape: {sk_X.shape}")
        print(f"  Projection correlation with sklearn: {np.round(corr, 4)}")
        if np.allclose(np.abs(X_proj), np.abs(sk_X), atol=1e-2):
            print("  ✅ Results match sklearn (up to sign)!")
        else:
            print("  ⚠️  Results differ slightly")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
