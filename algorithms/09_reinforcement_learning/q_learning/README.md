# Q-Learning

> **Category:** Reinforcement Learning

---

## 1. One-Line Summary
Q-Learning is a model-free, off-policy reinforcement learning algorithm that learns the optimal action-value function Q(s, a) by bootstrapping from the maximum Q-value of the next state.

## 2. Intuition
Imagine a mouse learning to navigate a maze. After each move, it updates a mental "cheat sheet" that says: "When I was in this position and took that action, I got this reward, and the best thing I can do next is worth this much."

The key insight: Q-Learning assumes the mouse will act optimally in the future (uses the max), even if it sometimes explores randomly now. This makes it **off-policy** — it learns about the optimal policy while following a different (exploratory) policy.

## 3. The Math

**Bellman optimality equation (for Q-values):**

$$Q^*(s, a) = \mathbb{E}\left[r + \gamma \max_{a'} Q^*(s', a') \mid s, a\right]$$

**Q-Learning update (temporal difference):**

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\right]$$

**Epsilon-greedy action selection:**

$$a = \begin{cases} \text{random action} & \text{with probability } \epsilon \\ \arg\max_a Q(s, a) & \text{with probability } 1 - \epsilon \end{cases}$$

| Symbol | Meaning |
|--------|---------|
| Q(s, a) | Action-value for state s, action a |
| r | Reward received |
| γ | Discount factor (0–1) |
| α | Learning rate |
| ε | Exploration rate |

## 4. Pseudocode
```
Initialize Q(s, a) = 0 for all s, a
For each episode:
    s = env.reset()
    While not done:
        a = epsilon_greedy(s)
        s', r, done = env.step(a)
        Q(s, a) += lr * (r + gamma * max(Q(s', :)) - Q(s, a))
        s = s'
```

## 5. Assumptions & When to Use
- **Finite, discrete state and action spaces** (tabular setting).
- **Markov property:** next state depends only on current state and action.
- **Enough exploration** to visit all state-action pairs.
- **Best when:** you have a small, fully observable MDP and want the optimal policy.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Simple and well-understood | Only works for discrete state/action spaces |
| Off-policy (learns optimal policy from exploratory data) | Tabular — doesn't scale to large spaces |
| Guaranteed convergence to optimal Q* (with proper conditions) | Slow convergence in sparse reward environments |
| No environment model needed | Sensitive to hyperparameters (lr, γ, ε) |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Per step | O(|A|) | O(1) |
| Q-table | — | O(|S| · |A|) |

where |S| = states, |A| = actions.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` (α) | How much new info overrides old | 0.1–0.5; decrease over time |
| `gamma` (γ) | Discount for future rewards | 0.9–0.99; close to 1 for long horizons |
| `epsilon` (ε) | Exploration rate | Start at 1.0, decay to ~0.01 |
| `epsilon_decay` | How fast ε decreases | 0.99–0.999; slower decay = more exploration |

## 9. Implementation Notes
- Q-table is initialized to zeros (optimistic initialization would encourage exploration).
- Epsilon decays exponentially: ε ← max(ε_min, ε × ε_decay) after each episode.
- The TD target uses max over next Q-values, which makes it off-policy.
- We use an environment with a simple `step(action) → (next_state, reward, done)` interface.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Training Q-Learning agent...
  Episode 200, Avg Reward: -3.50, Epsilon: 0.134
  Episode 400, Avg Reward: 5.80, Epsilon: 0.018
  Evaluation (greedy policy, 10 episodes):
    Avg steps to goal: 6.2
    Avg reward: 4.8
```

## 11. Interview Q&A

**Q1: What's the difference between Q-Learning and SARSA?**
> Q-Learning is off-policy — it uses the max Q-value of the next state (optimal policy assumption). SARSA is on-policy — it uses the Q-value of the actual next action taken. Q-Learning is more aggressive (learns optimal policy directly); SARSA is more conservative (accounts for exploration).

**Q2: How does exploration vs exploitation work in Q-Learning?**
> Epsilon-greedy: with probability ε, take a random action (explore); with probability 1-ε, take the greedy action (exploit). Epsilon typically starts high and decays over episodes.

**Q3: What conditions guarantee Q-Learning converges?**
> (1) All state-action pairs visited infinitely often. (2) Learning rate decays appropriately (∑α = ∞, ∑α² < ∞). (3) Finite MDP with bounded rewards. Under these, Q converges to Q* with probability 1.

**Q4: Why does Q-Learning sometimes overestimate Q-values?**
> The max operator introduces a positive bias — the max of noisy estimates tends to be an overestimate. Double Q-Learning fixes this by using two separate Q-tables.

**Q5: How would you extend Q-Learning to continuous state spaces?**
> Use function approximation: a neural network (DQN) maps states to Q-values. This introduces deep reinforcement learning, with techniques like experience replay and target networks for stability.

## 12. Further Reading
- "Learning from Delayed Rewards" by Watkins (1989) — original PhD thesis
- Chapter 6 of "Reinforcement Learning: An Introduction" by Sutton & Barto
- "Playing Atari with Deep Reinforcement Learning" by Mnih et al. (2013) — DQN paper
