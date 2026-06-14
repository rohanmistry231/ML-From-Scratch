"""
SARSA — From Scratch
======================
Tabular SARSA (State-Action-Reward-State-Action) for reinforcement learning.
On-policy Temporal Difference learning.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np


class SARSA:
    """
    Tabular SARSA agent.

    Learns an action-value function Q(s, a) using on-policy
    Temporal Difference learning. Unlike Q-Learning, SARSA uses
    the action actually taken by the current policy for the bootstrap target.

    Parameters
    ----------
    n_states : int
        Number of discrete states.
    n_actions : int
        Number of discrete actions.
    learning_rate : float, default=0.1
        Step size for Q-value updates (alpha).
    gamma : float, default=0.99
        Discount factor for future rewards.
    epsilon : float, default=1.0
        Exploration rate for epsilon-greedy policy.
    epsilon_decay : float, default=0.995
        Decay factor for epsilon per episode.
    min_epsilon : float, default=0.01
        Minimum exploration rate.
    random_state : int, default=42
        Seed for reproducibility.

    Attributes
    ----------
    Q_ : np.ndarray of shape (n_states, n_actions)
        Action-value function table.
    """

    def __init__(self, n_states: int, n_actions: int, learning_rate: float = 0.1,
                 gamma: float = 0.99, epsilon: float = 1.0,
                 epsilon_decay: float = 0.995, min_epsilon: float = 0.01,
                 random_state: int = 42):
        self.n_states = n_states
        self.n_actions = n_actions
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.rng = np.random.RandomState(random_state)
        self.Q_ = np.zeros((n_states, n_actions))

    def _epsilon_greedy(self, state: int) -> int:
        """Select action using epsilon-greedy policy."""
        if self.rng.rand() < self.epsilon:
            return int(self.rng.randint(self.n_actions))
        return int(np.argmax(self.Q_[state]))

    def fit(self, env, n_episodes: int = 1000, max_steps: int = 100,
            verbose: bool = False) -> np.ndarray:
        """
        Train the SARSA agent on the given environment.

        Parameters
        ----------
        env : object
            Environment with step(action) returning (next_state, reward, done),
            and reset() returning initial state.
        n_episodes : int, default=1000
            Number of training episodes.
        max_steps : int, default=100
            Maximum steps per episode.
        verbose : bool, default=False
            Whether to print progress.

        Returns
        -------
        np.ndarray of episode rewards.
        """
        rewards_per_episode = np.zeros(n_episodes)

        for episode in range(n_episodes):
            state = env.reset()
            action = self._epsilon_greedy(state)
            total_reward = 0.0

            for _ in range(max_steps):
                next_state, reward, done = env.step(action)

                # On-policy: choose next action using current policy
                next_action = self._epsilon_greedy(next_state)

                # SARSA update: uses the actual next action
                td_target = reward + self.gamma * self.Q_[next_state, next_action]
                self.Q_[state, action] += self.lr * (td_target - self.Q_[state, action])

                total_reward += reward
                state, action = next_state, next_action

                if done:
                    break

            rewards_per_episode[episode] = total_reward
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

            if verbose and (episode + 1) % 200 == 0:
                avg = np.mean(rewards_per_episode[max(0, episode - 199):episode + 1])
                print(f"Episode {episode + 1}, Avg Reward: {avg:.2f}, Epsilon: {self.epsilon:.3f}")

        return rewards_per_episode

    def predict(self, state: int) -> int:
        """
        Choose the best action for a given state (greedy policy).

        Parameters
        ----------
        state : int
            Current state index.

        Returns
        -------
        int — action index with highest Q-value.
        """
        return int(np.argmax(self.Q_[state]))
