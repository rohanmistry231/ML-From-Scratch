"""
t-Distributed Stochastic Neighbor Embedding (t-SNE) — From Scratch
===================================================================
Non-linear dimensionality reduction that preserves pairwise distances.
"""

import numpy as np


class TSNE:
    """
    t-Distributed Stochastic Neighbor Embedding (t-SNE).

    Maps high-dimensional data to a low-dimensional space by minimising
    the KL divergence between Gaussian similarities in the original
    space and t-Student similarities in the embedding.

    Parameters
    ----------
    n_components : int, default=2
        Dimension of the embedding space.
    perplexity : float, default=30.0
        Effective number of neighbours used in the Gaussian kernel.
    learning_rate : float, default=200.0
        Gradient descent step size.
    n_iter : int, default=1000
        Number of gradient descent iterations.
    random_state : int or None, default=42
        Seed for reproducible initialisation.

    Attributes
    ----------
    embedding_ : np.ndarray of shape (n_samples, n_components)
        Low-dimensional embedding of the training data.
    """
    def __init__(
        self,
        n_components: int = 2,
        perplexity: float = 30.0,
        learning_rate: float = 200.0,
        n_iter: int = 1000,
        random_state: int = 42,
    ):
        self.n_components = n_components
        self.perplexity = perplexity
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.random_state = random_state
        self.embedding_ = None

    @staticmethod
    def _squared_pairwise_distances(X: np.ndarray) -> np.ndarray:
        sum_X = np.sum(X ** 2, axis=1)
        return sum_X[:, np.newaxis] + sum_X[np.newaxis, :] - 2 * X @ X.T

    @staticmethod
    def _binary_search_perplexity(
        D: np.ndarray, perplexity: float, tol: float = 1e-5, max_iter: int = 50
    ) -> np.ndarray:
        n = D.shape[0]
        P = np.zeros((n, n))
        for i in range(n):
            beta = 1.0
            lo, hi = None, None
            for _ in range(max_iter):
                row = D[i, np.arange(n) != i]
                ex = np.exp(-beta * row)
                sum_ex = np.sum(ex)
                if sum_ex == 0:
                    break
                H = np.log(sum_ex) + beta * np.sum(row * ex) / sum_ex
                Hdiff = H - np.log(perplexity)
                if np.abs(Hdiff) < tol:
                    break
                if Hdiff > 0:
                    lo = beta
                    if hi is None:
                        beta *= 2
                    else:
                        beta = (lo + hi) / 2
                else:
                    hi = beta
                    if lo is None:
                        beta /= 2
                    else:
                        beta = (lo + hi) / 2
            ex = np.exp(-beta * D[i, np.arange(n) != i])
            P[i, np.arange(n) != i] = ex / (np.sum(ex) + 1e-12)
        return (P + P.T) / (2 * n)

    def fit(self, X: np.ndarray) -> "TSNE":
        """
        Compute the t-SNE embedding.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        self
        """
        X = np.array(X, dtype=np.float64)
        n = X.shape[0]

        D = self._squared_pairwise_distances(X)
        np.fill_diagonal(D, 0.0)

        P = self._binary_search_perplexity(D, self.perplexity)
        P = np.maximum(P, 1e-12)

        rng = np.random.RandomState(self.random_state)
        Y = rng.randn(n, self.n_components).astype(np.float64) * 1e-4

        gains = np.ones_like(Y)
        Y_prev = np.zeros_like(Y)

        for iteration in range(self.n_iter):
            D_embed = self._squared_pairwise_distances(Y)
            np.fill_diagonal(D_embed, 0.0)

            Q_numer = 1.0 / (1.0 + D_embed)
            np.fill_diagonal(Q_numer, 0.0)
            Q = Q_numer / (np.sum(Q_numer) + 1e-12)
            Q = np.maximum(Q, 1e-12)

            PQ_diff = P - Q
            grad = np.zeros_like(Y)
            for i in range(n):
                diff = Y[i] - Y
                grad[i] = 4 * np.sum(
                    PQ_diff[i, :, np.newaxis] * Q_numer[i, :, np.newaxis] * diff,
                    axis=0,
                )

            gains = (gains + 0.2) * (np.sign(grad) != np.sign(Y_prev)).astype(float)
            gains = (gains * 0.8) + 0.2 * (
                np.sign(grad) == np.sign(Y_prev)
            ).astype(float)
            gains = np.clip(gains, 0.01, None)

            Y_prev = grad.copy()
            Y -= self.learning_rate * gains * grad
            Y = Y - np.mean(Y, axis=0)

        self.embedding_ = Y
        return self

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit and return the embedding in one step.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)

        Returns
        -------
        np.ndarray of shape (n_samples, n_components)
        """
        self.fit(X)
        return self.embedding_
