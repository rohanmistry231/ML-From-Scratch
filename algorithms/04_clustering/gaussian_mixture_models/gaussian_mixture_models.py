"""
Gaussian Mixture Models (EM Algorithm) — From Scratch
============================================================
Probabilistic clustering where each cluster is a Gaussian
distribution. Uses Expectation-Maximization to estimate the
parameters (means, covariances, mixing coefficients) that
maximize the likelihood of the observed data.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class GaussianMixtureModels:
    """
    Gaussian Mixture Model fitted via Expectation-Maximization.

    Each cluster k has:
    - mean μ_k (vector)
    - covariance Σ_k (matrix)
    - mixing coefficient π_k (scalar, sum to 1)

    The E-step computes responsibilities: P(cluster | data).
    The M-step re-estimates parameters from weighted statistics.

    Parameters
    ----------
    n_components : int, default=3
        Number of Gaussian components (clusters).
    max_iter : int, default=300
        Maximum EM iterations.
    tol : float, default=1e-4
        Convergence threshold for log-likelihood.
    covariance_type : str, default="full"
        Type of covariance: "full" (per-component full matrix) or
        "diag" (per-component diagonal) or "spherical" (single variance).
    random_state : int, default=42
        Seed for reproducibility.

    Attributes
    ----------
    means_ : np.ndarray of shape (n_components, n_features)
        Learned component means.
    covariances_ : np.ndarray of shape (n_components, n_features, n_features)
        Learned component covariances.
    weights_ : np.ndarray of shape (n_components,)
        Learned mixing coefficients (sum to 1).
    labels_ : np.ndarray of shape (n_samples,)
        Hard cluster assignment (argmax of responsibilities).
    n_iter_ : int
        Number of EM iterations run.
    log_likelihood_ : float
        Log-likelihood at convergence.
    """

    def __init__(
        self,
        n_components: int = 3,
        max_iter: int = 300,
        tol: float = 1e-4,
        covariance_type: str = "full",
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.covariance_type = covariance_type
        self.random_state = random_state
        self.means_ = None
        self.covariances_ = None
        self.weights_ = None
        self.labels_ = None
        self.n_iter_ = 0
        self.log_likelihood_ = None

    def _gaussian_pdf(
        self, X: np.ndarray, mean: np.ndarray, cov: np.ndarray
    ) -> np.ndarray:
        """
        Compute multivariate Gaussian PDF for each sample.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
        mean : np.ndarray of shape (n_features,)
        cov : np.ndarray of shape (n_features, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        n_features = X.shape[1]
        diff = X - mean

        # Add small regularization to ensure positive-definite
        cov_reg = cov + np.eye(n_features) * 1e-6

        # Compute log determinant and inverse via Cholesky
        try:
            L = np.linalg.cholesky(cov_reg)
        except np.linalg.LinAlgError:
            cov_reg += np.eye(n_features) * 1e-3
            L = np.linalg.cholesky(cov_reg)

        # log|Σ| = 2 * sum(log(diag(L)))
        log_det = 2 * np.sum(np.log(np.diag(L)))

        # Solve L y = diff, then compute squared Mahalanobis distance
        y = np.linalg.solve(L, diff.T)
        mahalanobis = np.sum(y ** 2, axis=0)

        log_prob = (
            -0.5 * n_features * np.log(2 * np.pi)
            - 0.5 * log_det
            - 0.5 * mahalanobis
        )
        return np.exp(log_prob)

    def _initialize(self, X: np.ndarray) -> None:
        """Initialize means, covariances, weights."""
        rng = np.random.RandomState(self.random_state)
        n_samples, n_features = X.shape

        # Initialize means with K-Means++ style random samples
        idx = rng.choice(n_samples, self.n_components, replace=False)
        self.means_ = X[idx].copy()

        # Initialize covariances as identity scaled by data variance
        var = np.var(X, axis=0).mean()
        self.covariances_ = np.array([
            np.eye(n_features) * var for _ in range(self.n_components)
        ])

        # Initialize weights uniformly
        self.weights_ = np.ones(self.n_components) / self.n_components

    def _e_step(self, X: np.ndarray) -> np.ndarray:
        """
        Expectation step: compute responsibilities.

        Returns
        -------
        responsibilities : np.ndarray of shape (n_samples, n_components)
        """
        n_samples = X.shape[0]
        responsibilities = np.zeros((n_samples, self.n_components))

        for k in range(self.n_components):
            responsibilities[:, k] = (
                self.weights_[k] * self._gaussian_pdf(X, self.means_[k], self.covariances_[k])
            )

        # Normalize to get posterior probabilities
        total = responsibilities.sum(axis=1, keepdims=True)
        total = np.maximum(total, 1e-300)
        responsibilities /= total
        return responsibilities

    def _m_step(
        self, X: np.ndarray, responsibilities: np.ndarray
    ) -> None:
        """
        Maximization step: update parameters using weighted estimates.
        """
        n_samples, n_features = X.shape
        nk = responsibilities.sum(axis=0)  # effective count per component
        nk = np.maximum(nk, 1e-300)

        # Update weights
        self.weights_ = nk / n_samples

        # Update means
        self.means_ = (responsibilities.T @ X) / nk[:, np.newaxis]

        # Update covariances
        for k in range(self.n_components):
            diff = X - self.means_[k]
            weighted_diff = responsibilities[:, k:k + 1] * diff
            if self.covariance_type == "full":
                cov = (weighted_diff.T @ diff) / nk[k]
                # Ensure symmetry
                cov = (cov + cov.T) / 2
                self.covariances_[k] = cov
            elif self.covariance_type == "diag":
                diag = np.sum(weighted_diff * diff, axis=0) / nk[k]
                self.covariances_[k] = np.diag(diag)
            elif self.covariance_type == "spherical":
                var = np.sum(weighted_diff * diff) / (nk[k] * n_features)
                self.covariances_[k] = np.eye(n_features) * var

    def _compute_log_likelihood(
        self, X: np.ndarray, responsibilities: np.ndarray
    ) -> float:
        """Compute log-likelihood of data under current parameters."""
        n_samples = X.shape[0]
        log_lik = 0.0
        for i in range(n_samples):
            total = 0.0
            for k in range(self.n_components):
                val = self._gaussian_pdf(X[i:i + 1], self.means_[k], self.covariances_[k])
                total += float(self.weights_[k] * val.item())
            log_lik += np.log(max(total, 1e-300))
        return float(log_lik)

    def fit(self, X: np.ndarray) -> "GaussianMixtureModels":
        """
        Fit GMM to the data using EM algorithm.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training data.

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        self._initialize(X)

        prev_log_lik = -np.inf

        for i in range(self.max_iter):
            # E-step
            responsibilities = self._e_step(X)

            # M-step
            self._m_step(X, responsibilities)

            # Check convergence
            log_lik = self._compute_log_likelihood(X, responsibilities)
            self.n_iter_ = i + 1

            if abs(log_lik - prev_log_lik) < self.tol:
                break
            prev_log_lik = log_lik

        self.log_likelihood_ = log_lik

        # Hard assignment
        responsibilities = self._e_step(X)
        self.labels_ = np.argmax(responsibilities, axis=1)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for new data.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """
        X = np.array(X, dtype=np.float64)
        responsibilities = np.zeros((X.shape[0], self.n_components))
        for k in range(self.n_components):
            responsibilities[:, k] = (
                self.weights_[k]
                * self._gaussian_pdf(X, self.means_[k], self.covariances_[k])
            )
        return np.argmax(responsibilities, axis=1)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return cluster labels."""
        self.fit(X)
        return self.labels_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict posterior probabilities for each component.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_components)
        """
        X = np.array(X, dtype=np.float64)
        responsibilities = np.zeros((X.shape[0], self.n_components))
        for k in range(self.n_components):
            responsibilities[:, k] = (
                self.weights_[k]
                * self._gaussian_pdf(X, self.means_[k], self.covariances_[k])
            )
        total = responsibilities.sum(axis=1, keepdims=True)
        total = np.maximum(total, 1e-300)
        return responsibilities / total
