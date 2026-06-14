"""
Linear Discriminant Analysis (LDA) — From Scratch
============================================================
Supervised dimensionality reduction that maximises class separation.
"""

import numpy as np


class LDA:
    """
    Linear Discriminant Analysis (LDA) for dimensionality reduction.

    Finds a linear projection that maximises the ratio of between-class
    to within-class scatter.

    Parameters
    ----------
    n_components : int, optional
        Number of dimensions to project into.
        If None, defaults to (n_classes - 1).

    Attributes
    ----------
    W : np.ndarray of shape (n_features, n_components)
        Projection matrix (columns are the discriminant directions).
    classes_ : np.ndarray
        Unique class labels seen during fit.
    explained_variance_ratio_ : np.ndarray of shape (n_components,)
        Fraction of between-class scatter captured by each direction.
    """

    def __init__(self, n_components: int = None):
        self.n_components = n_components
        self.W = None
        self.classes_ = None
        self.explained_variance_ratio_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LDA":
        """
        Compute the LDA projection matrix from data and labels.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training data.
        y : np.ndarray of shape (n_samples,)
            Class labels.

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        y = np.array(y)
        self.classes_ = np.unique(y)
        n_features = X.shape[1]
        n_classes = len(self.classes_)

        if self.n_components is None:
            self.n_components = n_classes - 1

        mean_total = np.mean(X, axis=0)

        S_W = np.zeros((n_features, n_features))
        S_B = np.zeros((n_features, n_features))

        for c in self.classes_:
            X_c = X[y == c]
            mean_c = np.mean(X_c, axis=0)
            S_W += (X_c - mean_c).T @ (X_c - mean_c)

            n_c = X_c.shape[0]
            mean_diff = (mean_c - mean_total).reshape(-1, 1)
            S_B += n_c * mean_diff @ mean_diff.T

        A = np.linalg.pinv(S_W) @ S_B
        eigenvalues, eigenvectors = np.linalg.eigh(A)

        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        self.W = eigenvectors[:, :self.n_components]

        pos_mask = eigenvalues > 1e-12
        nonzero_vals = eigenvalues[pos_mask]
        total_between = np.sum(nonzero_vals)
        self.explained_variance_ratio_ = np.array([
            eigenvalues[i] / total_between if total_between > 0 else 0.0
            for i in range(self.n_components)
        ])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Project data onto the discriminant directions.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_components)
        """
        X = np.array(X, dtype=np.float64)
        return X @ self.W

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Fit the model and then transform the data in one step.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        y : np.ndarray of shape (n_samples,)

        Returns
        -------
        np.ndarray of shape (n_samples, n_components)
        """
        self.fit(X, y)
        return self.transform(X)
