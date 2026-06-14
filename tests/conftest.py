import numpy as np
import pytest


@pytest.fixture
def synthetic_regression_data():
    np.random.seed(42)
    X = np.random.randn(200, 3)
    true_w = np.array([2.5, -1.3, 0.7])
    y = X @ true_w + np.random.randn(200) * 0.5
    split = 150
    return X[:split], X[split:], y[:split], y[split:]


@pytest.fixture
def synthetic_classification_data():
    np.random.seed(42)
    X = np.random.randn(200, 4)
    centers = np.array([[0, 0, 0, 0], [2, 2, 2, 2], [-2, -2, -2, -2]])
    y = np.repeat([0, 1, 2], [67, 67, 66])
    np.random.shuffle(y)
    for i in range(3):
        mask = y == i
        X[mask] += centers[i] + np.random.randn(np.sum(mask), 4) * 0.5
    split = 140
    return X[:split], X[split:], y[:split], y[split:]


@pytest.fixture
def synthetic_clustering_data():
    np.random.seed(42)
    X = np.vstack([
        np.random.randn(100, 2) + [0, 0],
        np.random.randn(100, 2) + [5, 0],
        np.random.randn(100, 2) + [2.5, 5],
    ])
    return X
