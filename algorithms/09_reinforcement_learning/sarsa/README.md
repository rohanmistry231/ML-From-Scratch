# SARSA

> **Category:** Reinforcement Learning

---

## 1. One-Line Summary
SARSA (State-Action-Reward-State-Action) is a model-free, on-policy reinforcement learning algorithm that learns the action-value function Q(s, a) using the action actually taken by the current policy.

## 2. Intuition
SARSA is the cautious cousin of Q-Learning. While Q-Learning assumes you'll always do the optimal thing next (max Q), SARSA accounts for the fact that your current policy might still explore.

Imagine a robot navigating near a cliff: Q-Learning might learn a path that hugs the edge (optimal in theory), while SARSA learns a safer path further from the cliff — because during training, it "knows" it might slip (explore) and fall off. SARSA's policy reflects the actual behavior, including exploration.

## 3. The Math

**SARSA update (on-policy TD):**

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[r + \gamma Q(s', a') - Q(s, a)\right]$$

**where a' is the action actually taken in state s' under the current policy.**

Compare with Q-Learning (off-policy):

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\right]$$

| Symbol | Meaning |
|--------|---------|
| Q(s, a) | Action-value for state s, action a |
| r | Reward received |
| s', a' | Next state and next action (from current policy) |
| γ | Discount factor |
| α | Learning rate |

## 4. Pseudocode
```
Initialize Q(s, a) = 0 for all s, a
For each episode:
    s = env.reset()
    a = epsilon_greedy(s)           # first action from current policy
    While not done:
        s', r, done = env.step(a)
        a' = epsilon_greedy(s')     # next action from current policy
        Q(s, a) += lr * (r + gamma * Q(s', a') - Q(s, a))
        s, a = s', a'
```

## 5. Assumptions & When to Use
- **Finite, discrete state and action spaces** (tabular setting).
- **Markov property** — state captures all relevant history.
- **On-policy evaluation** — you care about the actual behavior policy, not just the optimal one.
- **Best when:** safety matters during training (e.g., robot navigation), or when the exploration policy is fixed.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| On-policy — learns the value of the actual policy | Doesn't directly learn the optimal policy |
| More conservative in risky environments | Slower to find optimal policy |
| Smoother learning curves | Slightly more complex (must track a') |
| Converges to Q^π (value of policy π) | Sensitive to policy changes during training |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Per step | O(|A|) | O(1) |
| Q-table | — | O(|S| · |A|) |

where |S| = states, |A| = actions.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` (α) | Step size for Q-value updates | 0.1–0.5 |
| `gamma` (γ) | Discount factor | 0.9–0.99 |
| `epsilon` (ε) | Exploration rate | Start 1.0, decay to ~0.01 |
| `epsilon_decay` | Decay per episode | 0.99–0.999 |

Same as Q-Learning — the difference is in the update rule, not the hyperparameters.

## 9. Implementation Notes
- The key difference from Q-Learning: we must select a' (the next action) *before* updating Q(s, a).
- The update uses Q(s', a') directly, not max over Q(s', :).
- In the example, the same epsilon-greedy policy is used for both behavior and target (on-policy).
- For greedy evaluation after training, we call `predict(state)` which uses argmax.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Training SARSA agent...
  Episode 200, Avg Reward: -4.10, Epsilon: 0.134
  Episode 400, Avg Reward: 5.20, Epsilon: 0.018
  Evaluation (greedy policy, 10 episodes):
    Avg steps to goal: 6.8
    Avg reward: 3.2
```

## 11. Interview Q&A

**Q1: What does SARSA stand for?**
> State-Action-Reward-State-Action — the quintuple (s, a, r, s', a') used in each update step. The name captures the full transition SARSA uses to learn.

**Q2: How does on-policy vs off-policy affect the learned behavior?**
> On-policy (SARSA) learns the value of the actual policy, including exploration. Off-policy (Q-Learning) learns the value of the optimal policy regardless of exploration. In a cliff-walking environment, SARSA learns a safer path because it accounts for the chance of slipping near the edge.

**Q3: When would you prefer SARSA over Q-Learning?**
> When you care about the actual return during training (not just the final optimal policy), or when the environment is risky and you want a conservative policy. SARSA's on-policy nature makes it safer during learning.

**Q4: Can SARSA converge to the optimal policy?**
> Yes, as ε → 0 and the policy becomes greedy, SARSA's learned Q-values converge to Q* (same optimal limit as Q-Learning). But during exploration, SARSA tracks the value of the exploratory policy, which is different from Q*.

**Q5: What's Expected SARSA?**
> Expected SARSA replaces the single next-action Q-value with an expectation over all actions: ∑ π(a'|s') Q(s', a'). This reduces variance in the update and can learn more efficiently than vanilla SARSA.

## 12. Further Reading
- "Reinforcement Learning: An Introduction" by Sutton & Barto (Chapter 6)
- "Expected SARSA" paper by Van Seijen et al. (2009)
- SARSA vs Q-Learning: Cliff Walking example in Sutton & Barto
