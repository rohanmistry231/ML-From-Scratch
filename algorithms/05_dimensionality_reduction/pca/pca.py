"""
Principal Component Analysis (PCA) — From Scratch
============================================================
Dimensionality reduction via eigenvalue decomposition of the
covariance matrix.
"""

import numpy as np


class PCA:
    """
    Principal Component Analysis (PCA).

    Finds the directions of maximum variance in the data and projects
    onto a lower-dimensional subspace defined by the top eigenvectors
    of the covariance matrix.

    Parameters
    ----------
    n_components : int, default=2
        Number of principal components to keep.

    Attributes
    ----------
    components_ : np.ndarray of shape (n_features, n_components)
        Principal axes in feature space (eigenvectors of cov matrix).
    mean_ : np.ndarray of shape (n_features,)
        Per-feature mean (used to center data during transform).
    explained_variance_ratio_ : np.ndarray of shape (n_components,)
        Fraction of total variance explained by each component.
    eigenvalues_ : np.ndarray of shape (n_features,)
        All eigenvalues sorted in descending order.
    """

    def __init__(self, n_components: int = 2):
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.explained_variance_ratio_ = None
        self.eigenvalues_ = None

    def fit(self, X: np.ndarray) -> "PCA":
        """
        Compute the principal components from data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_

        cov = np.cov(X_centered, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)

        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        self.eigenvalues_ = eigenvalues
        self.components_ = eigenvectors[:, :self.n_components]
        total_var = np.sum(eigenvalues)
        self.explained_variance_ratio_ = (
            eigenvalues[:self.n_components] / total_var
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Project data onto the principal components.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_components)
        """
        X = np.array(X, dtype=np.float64)
        X_centered = X - self.mean_
        return X_centered @ self.components_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the model and then transform the data in one step.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_components)
        """
        self.fit(X)
        return self.transform(X)
