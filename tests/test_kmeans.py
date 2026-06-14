import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "algorithms", "04_clustering", "k_means"))
from k_means import KMeans

class TestKMeans:
    def test_fit_predict_shapes(self, synthetic_clustering_data):
        kmeans = KMeans(n_clusters=3, random_state=42)
        kmeans.fit(synthetic_clustering_data)
        assert kmeans.centroids_.shape == (3, 2)
        assert kmeans.labels_.shape == (300,)
        assert len(np.unique(kmeans.labels_)) == 3

    def test_predict_assignments(self, synthetic_clustering_data):
        kmeans = KMeans(n_clusters=3, random_state=42)
        kmeans.fit(synthetic_clustering_data)
        preds = kmeans.predict(synthetic_clustering_data[:10])
        assert preds.shape == (10,)
        assert np.all(preds >= 0)
        assert np.all(preds < 3)

    def test_sklearn_agreement(self, synthetic_clustering_data):
        pytest.importorskip("sklearn")
        from sklearn.cluster import KMeans as SKKMeans
        from sklearn.metrics import adjusted_rand_score
        sk = SKKMeans(n_clusters=3, random_state=42, n_init='auto')
        sk_labels = sk.fit_predict(synthetic_clustering_data)
        kmeans = KMeans(n_clusters=3, random_state=42)
        our_labels = kmeans.fit_predict(synthetic_clustering_data)
        ari = adjusted_rand_score(sk_labels, our_labels)
        assert ari >= 0.8
