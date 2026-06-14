import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "05_dimensionality_reduction", "pca"))
from pca import PCA

class TestPCA:
    def test_dimensionality_reduction(self):
        np.random.seed(42)
        X = np.random.randn(50, 5)
        pca = PCA(n_components=2)
        X_r = pca.fit_transform(X)
        assert X_r.shape == (50, 2)

    def test_explained_variance_ratio(self):
        np.random.seed(42)
        X = np.random.randn(100, 4)
        pca = PCA(n_components=2)
        pca.fit(X)
        assert pca.explained_variance_ratio_.shape == (2,)
        assert np.all(pca.explained_variance_ratio_ >= 0)
        assert np.all(pca.explained_variance_ratio_ <= 1)

    def test_sklearn_agreement(self):
        pytest.importorskip("sklearn")
        np.random.seed(42)
        X = np.random.randn(50, 4)
        from sklearn.decomposition import PCA as SKPCA
        sk = SKPCA(n_components=2)
        sk_X = sk.fit_transform(X)
        pca = PCA(n_components=2)
        our_X = pca.fit_transform(X)
        corr = np.corrcoef(np.abs(sk_X.T), np.abs(our_X.T))
        assert np.mean(corr[0:2, 2:4]) > 0.9
