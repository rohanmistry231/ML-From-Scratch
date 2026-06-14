"""
Singular Value Decomposition (SVD) — From Scratch
============================================================
Dimensionality reduction via truncated SVD.
"""

import numpy as np


class SVD:
    """
    Singular Value Decomposition (SVD) for dimensionality reduction.

    Factorizes the data matrix X into U Σ V^T and projects onto the
    top-k right singular vectors (V_k) to obtain a low-rank embedding.

    Parameters
    ----------
    n_components : int, default=2
        Number of singular values/vectors to retain.

    Attributes
    ----------
    U : np.ndarray of shape (n_samples, n_components)
        Left singular vectors corresponding to top components.
    S : np.ndarray of shape (n_components,)
        Top singular values.
    Vt : np.ndarray of shape (n_components, n_features)
        Right singular vectors (rows are components).
    explained_variance_ratio_ : np.ndarray of shape (n_components,)
        Proportion of total variance explained by each component.
    """

    def __init__(self, n_components: int = 2):
        self.n_components = n_components
        self.U = None
        self.S = None
        self.Vt = None
        self.explained_variance_ratio_ = None

    def fit(self, X: np.ndarray) -> "SVD":
        """
        Compute the full SVD and store the top-n_components factors.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)

        self.U_full, self.S_full, self.Vt_full = np.linalg.svd(
            X, full_matrices=False
        )

        self.S = self.S_full[:self.n_components]
        self.U = self.U_full[:, :self.n_components]
        self.Vt = self.Vt_full[:self.n_components]

        total_var = np.sum(self.S_full ** 2)
        var_explained = np.sum(self.S ** 2)
        self.explained_variance_ratio_ = (
            self.S ** 2 / total_var if total_var > 0 else np.zeros(self.n_components)
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Project data onto the top right singular vectors.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_components)
        """
        X = np.array(X, dtype=np.float64)
        V_k = self.Vt.T
        return X @ V_k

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
