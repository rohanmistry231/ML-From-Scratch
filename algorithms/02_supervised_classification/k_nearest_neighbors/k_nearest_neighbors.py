"""
K-Nearest Neighbors (KNN) — From Scratch
===========================================
Classifier and Regressor using majority vote / mean of k nearest neighbors.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np
from collections import Counter
from utils.distances import euclidean


class KNeighborsClassifier:
    """
    K-Nearest Neighbors Classifier.

    Predicts the class label by majority vote among the k nearest training
    samples in feature space.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors to use.
    metric : str, default='euclidean'
        Distance metric to use. Currently supports 'euclidean', 'manhattan'.

    Attributes
    ----------
    X_train_ : np.ndarray of shape (n_samples, n_features)
        Stored training features.
    y_train_ : np.ndarray of shape (n_samples,)
        Stored training labels.
    classes_ : np.ndarray of shape (n_classes,)
        Unique class labels.
    """

    def __init__(self, n_neighbors: int = 5, metric: str = "euclidean"):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.X_train_ = None
        self.y_train_ = None
        self.classes_ = None

    def _distance(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """Compute distance between two points using the chosen metric."""
        if self.metric == "euclidean":
            return euclidean(x1, x2)
        elif self.metric == "manhattan":
            return np.sum(np.abs(x1 - x2))
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNeighborsClassifier":
        """
        Store the training data (lazy learner).

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        self.X_train_ = np.array(X, dtype=np.float64)
        self.y_train_ = np.array(y, dtype=np.float64).ravel()
        self.classes_ = np.unique(self.y_train_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples in X.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        X = np.array(X, dtype=np.float64)
        predictions = np.zeros(X.shape[0], dtype=self.y_train_.dtype)

        for i, x in enumerate(X):
            distances = np.array([self._distance(x, x_train) for x_train in self.X_train_])
            k_idx = np.argsort(distances)[:self.n_neighbors]
            k_labels = self.y_train_[k_idx]
            predictions[i] = Counter(k_labels).most_common(1)[0][0]

        return predictions

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities based on neighbor proportions.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
        """
        X = np.array(X, dtype=np.float64)
        probas = np.zeros((X.shape[0], len(self.classes_)))
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}

        for i, x in enumerate(X):
            distances = np.array([self._distance(x, x_train) for x_train in self.X_train_])
            k_idx = np.argsort(distances)[:self.n_neighbors]
            k_labels = self.y_train_[k_idx]
            for label in k_labels:
                probas[i, class_to_idx[label]] += 1.0
            probas[i] /= self.n_neighbors

        return probas


class KNeighborsRegressor:
    """
    K-Nearest Neighbors Regressor.

    Predicts the target value by averaging the values of the k nearest
    training samples.

    Parameters
    ----------
    n_neighbors : int, default=5
        Number of neighbors to use.
    metric : str, default='euclidean'
        Distance metric to use.

    Attributes
    ----------
    X_train_ : np.ndarray
        Stored training features.
    y_train_ : np.ndarray
        Stored training targets.
    """

    def __init__(self, n_neighbors: int = 5, metric: str = "euclidean"):
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.X_train_ = None
        self.y_train_ = None

    def _distance(self, x1: np.ndarray, x2: np.ndarray) -> float:
        if self.metric == "euclidean":
            return euclidean(x1, x2)
        elif self.metric == "manhattan":
            return np.sum(np.abs(x1 - x2))
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNeighborsRegressor":
        """
        Store the training data (lazy learner).

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        self
        """
        self.X_train_ = np.array(X, dtype=np.float64)
        self.y_train_ = np.array(y, dtype=np.float64).ravel()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict target values for samples in X.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        X = np.array(X, dtype=np.float64)
        predictions = np.zeros(X.shape[0])

        for i, x in enumerate(X):
            distances = np.array([self._distance(x, x_train) for x_train in self.X_train_])
            k_idx = np.argsort(distances)[:self.n_neighbors]
            predictions[i] = np.mean(self.y_train_[k_idx])

        return predictions
