"""
Hidden Markov Model — From Scratch
====================================
HMM with Forward-Backward algorithm (smoothing)
and Viterbi decoding (most likely state sequence).

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class HiddenMarkovModel:
    """
    Hidden Markov Model with discrete observations.

    Implements the Forward algorithm (alpha-pass), Backward algorithm
    (beta-pass), and Viterbi decoding for finding the most likely
    sequence of hidden states.

    Parameters
    ----------
    n_states : int
        Number of hidden states.
    n_obs : int
        Number of possible observation symbols.
    random_state : int, default=42
        Seed for reproducibility.

    Attributes
    ----------
    A_ : np.ndarray of shape (n_states, n_states)
        State transition matrix: A[i, j] = P(s_j | s_i).
    B_ : np.ndarray of shape (n_states, n_obs)
        Emission matrix: B[i, k] = P(o_k | s_i).
    pi_ : np.ndarray of shape (n_states,)
        Initial state distribution.
    """

    def __init__(self, n_states: int, n_obs: int, random_state: int = 42):
        self.n_states = n_states
        self.n_obs = n_obs
        self.rng = np.random.RandomState(random_state)
        self.A_ = None
        self.B_ = None
        self.pi_ = None

    def _normalize(self, x: np.ndarray, axis: int = -1) -> np.ndarray:
        """Normalize array to sum to 1 along given axis."""
        return x / (x.sum(axis=axis, keepdims=True) + 1e-16)

    def initialize_random(self) -> "HiddenMarkovModel":
        """
        Initialize model parameters randomly.

        Returns
        -------
        self
        """
        self.A_ = self._normalize(self.rng.rand(self.n_states, self.n_states), axis=1)
        self.B_ = self._normalize(self.rng.rand(self.n_states, self.n_obs), axis=1)
        self.pi_ = self._normalize(self.rng.rand(self.n_states))
        return self

    def initialize_from_data(self, states: np.ndarray, obs: np.ndarray) -> "HiddenMarkovModel":
        """
        Initialize parameters via maximum likelihood estimation from
        fully observed state sequences and observation sequences.

        Parameters
        ----------
        states : np.ndarray of shape (n_seq, T)
            State sequences (integer encoded).
        obs : np.ndarray of shape (n_seq, T)
            Observation sequences (integer encoded).

        Returns
        -------
        self
        """
        n_seq, T = states.shape

        self.A_ = np.zeros((self.n_states, self.n_states))
        self.B_ = np.zeros((self.n_states, self.n_obs))
        self.pi_ = np.zeros(self.n_states)

        for s in range(n_seq):
            self.pi_[states[s, 0]] += 1
            for t in range(T - 1):
                self.A_[states[s, t], states[s, t + 1]] += 1
            for t in range(T):
                self.B_[states[s, t], obs[s, t]] += 1

        self.pi_ = self._normalize(self.pi_)
        self.A_ = self._normalize(self.A_, axis=1)
        self.B_ = self._normalize(self.B_, axis=1)

        return self

    def fit(self, obs_seqs: list) -> "HiddenMarkovModel":
        """
        Learn parameters via Baum-Welch (EM) algorithm.

        Parameters
        ----------
        obs_seqs : list of np.ndarray
            List of observation sequences.

        Returns
        -------
        self
        """
        if self.A_ is None:
            self.initialize_random()

        n_seqs = len(obs_seqs)
        max_iter = 50
        min_diff = 1e-4

        for iteration in range(max_iter):
            A_num = np.zeros((self.n_states, self.n_states))
            A_den = np.zeros(self.n_states)
            B_num = np.zeros((self.n_states, self.n_obs))
            B_den = np.zeros(self.n_states)
            pi_num = np.zeros(self.n_states)

            log_likelihood = 0.0

            for obs in obs_seqs:
                T = len(obs)
                alpha = self.forward(obs)
                beta = self.backward(obs)
                ll = np.log(np.sum(alpha[:, -1]))
                log_likelihood += ll

                # Gamma: P(s_t = i | O)
                gamma = alpha * beta
                gamma = self._normalize(gamma, axis=0)

                # Xi: P(s_t = i, s_{t+1} = j | O)
                for t in range(T - 1):
                    xi = (alpha[:, t:t + 1]
                          * (self.A_ * self.B_[:, obs[t + 1]][np.newaxis, :])
                          * beta[:, t + 1:t + 2])
                    xi = self._normalize(xi)
                    A_num += xi
                    A_den += gamma[:, t]

                pi_num += gamma[:, 0]

                for t in range(T):
                    B_num[:, obs[t]] += gamma[:, t]
                    B_den += gamma[:, t]

            # Update parameters
            self.pi_ = self._normalize(pi_num)
            self.A_ = self._normalize(A_num / (A_den[:, np.newaxis] + 1e-16), axis=1)
            self.B_ = self._normalize(B_num / (B_den[:, np.newaxis] + 1e-16), axis=1)

            if iteration > 0 and abs(log_likelihood - prev_ll) < min_diff:
                break
            prev_ll = log_likelihood

        return self

    def forward(self, obs: np.ndarray) -> np.ndarray:
        """
        Forward algorithm (alpha-pass).
        Computes alpha[t, i] = P(o_1...o_t, s_t = i | A, B, pi).

        Parameters
        ----------
        obs : np.ndarray of shape (T,)
            Observation sequence.

        Returns
        -------
        np.ndarray of shape (n_states, T) — alpha values.
        """
        T = len(obs)
        alpha = np.zeros((self.n_states, T))

        # Initialization
        alpha[:, 0] = self.pi_ * self.B_[:, obs[0]]

        # Induction
        for t in range(1, T):
            alpha[:, t] = self.B_[:, obs[t]] * (self.A_.T @ alpha[:, t - 1])

        return alpha

    def backward(self, obs: np.ndarray) -> np.ndarray:
        """
        Backward algorithm (beta-pass).
        Computes beta[t, i] = P(o_{t+1}...o_T | s_t = i, A, B, pi).

        Parameters
        ----------
        obs : np.ndarray of shape (T,)
            Observation sequence.

        Returns
        -------
        np.ndarray of shape (n_states, T) — beta values.
        """
        T = len(obs)
        beta = np.zeros((self.n_states, T))

        # Initialization
        beta[:, -1] = 1.0

        # Induction
        for t in range(T - 2, -1, -1):
            beta[:, t] = self.A_ @ (self.B_[:, obs[t + 1]] * beta[:, t + 1])

        return beta

    def viterbi(self, obs: np.ndarray) -> np.ndarray:
        """
        Viterbi algorithm for finding the most likely state sequence.

        Parameters
        ----------
        obs : np.ndarray of shape (T,)
            Observation sequence.

        Returns
        -------
        np.ndarray of shape (T,) — most likely hidden state sequence.
        """
        T = len(obs)

        delta = np.zeros((self.n_states, T))
        psi = np.zeros((self.n_states, T), dtype=int)

        delta[:, 0] = np.log(self.pi_ + 1e-16) + np.log(self.B_[:, obs[0]] + 1e-16)

        for t in range(1, T):
            for j in range(self.n_states):
                log_probs = delta[:, t - 1] + np.log(self.A_[:, j] + 1e-16)
                psi[j, t] = int(np.argmax(log_probs))
                delta[j, t] = log_probs[psi[j, t]] + np.log(self.B_[j, obs[t]] + 1e-16)

        states = np.zeros(T, dtype=int)
        states[-1] = int(np.argmax(delta[:, -1]))
        for t in range(T - 2, -1, -1):
            states[t] = psi[states[t + 1], t + 1]

        return states

    def score(self, obs: np.ndarray) -> float:
        """
        Compute the log-likelihood of an observation sequence.

        Parameters
        ----------
        obs : np.ndarray of shape (T,)
            Observation sequence.

        Returns
        -------
        float — log P(O | A, B, pi).
        """
        alpha = self.forward(obs)
        return float(np.log(np.sum(alpha[:, -1]) + 1e-16))
