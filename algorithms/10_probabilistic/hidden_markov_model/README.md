# Hidden Markov Model (HMM)

> **Category:** Probabilistic Models

---

## 1. One-Line Summary
A Hidden Markov Model is a probabilistic sequence model where the system is assumed to be a Markov process with unobserved (hidden) states, and each hidden state emits an observable symbol according to a probability distribution.

## 2. Intuition
Imagine you're in a room and can hear someone talking through the wall but can't see them. You hear words (observations), but you don't know the topic (hidden state). Based on how conversations typically flow (transitions) and what words are typical for each topic (emissions), you can infer the most likely topic sequence.

HMMs model exactly this: a sequence of hidden states (e.g., weather: Sunny/Rainy) that generate observable outputs (e.g., activities: Walk/Shop/Clean).

## 3. The Math

**Three fundamental problems:**

**1. Evaluation (Forward algorithm):** P(O | λ) — probability of observations given model.

$$\alpha_t(j) = \left[\sum_{i=1}^N \alpha_{t-1}(i) A_{ij}\right] B_j(o_t)$$

$$\alpha_1(j) = \pi_j B_j(o_1)$$

$$P(O | \lambda) = \sum_{i=1}^N \alpha_T(i)$$

**2. Decoding (Viterbi algorithm):** Most likely state sequence.

$$\delta_t(j) = \max_i \left[\delta_{t-1}(i) A_{ij}\right] B_j(o_t)$$

**3. Learning (Baum-Welch / EM):** Estimate A, B, π from data.

| Symbol | Meaning |
|--------|---------|
| N | Number of hidden states |
| M | Number of observation symbols |
| A | N×N state transition matrix |
| B | N×M emission matrix |
| π | Initial state distribution |
| O | Observation sequence |
| α_t(i) | Forward probability |

## 4. Pseudocode
```
Forward(O):
    1. α_1(j) = π_j * B_j(o_1)
    2. For t = 2..T:
        3. α_t(j) = B_j(o_t) * Σ_i α_{t-1}(i) * A_ij
    4. Return Σ_i α_T(i)

Backward(O):
    1. β_T(j) = 1
    2. For t = T-1..1:
        3. β_t(i) = Σ_j A_ij * B_j(o_{t+1}) * β_{t+1}(j)

Viterbi(O):
    1. δ_1(j) = log(π_j) + log(B_j(o_1))
    2. For t = 2..T:
        3. δ_t(j) = max_i(δ_{t-1}(i) + log(A_ij)) + log(B_j(o_t))
        4. ψ_t(j) = argmax_i(δ_{t-1}(i) + log(A_ij))
    5. Backtrack: s_T = argmax δ_T, then s_t = ψ_{t+1}(s_{t+1})
```

## 5. Assumptions & When to Use
- **Markov property:** hidden state depends only on the previous hidden state (first-order).
- **Output independence:** observation depends only on the current hidden state.
- **Stationarity:** transition and emission probabilities are time-invariant.
- **Best when:** modeling sequential data with latent structure — speech, POS tagging, bioinformatics, gesture recognition.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Well-studied with efficient algorithms | Markov and independence assumptions can be restrictive |
| Handles variable-length sequences | Discrete observations only (multinomial) |
| Interpretable parameters (A, B, π) | Local optima in EM training |
| Good for structured prediction | State count must be chosen a priori |

## 7. Time & Space Complexity
| Algorithm | Time | Space |
|-----------|------|-------|
| Forward | O(N²T) | O(NT) |
| Backward | O(N²T) | O(NT) |
| Viterbi | O(N²T) | O(NT) |
| Baum-Welch (per iter) | O(N²T) | O(N²) |

where N = states, T = sequence length.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_states` | Number of hidden states | Domain knowledge (e.g., 2 for weather) or cross-validation |
| `n_obs` | Number of observation symbols | Determined by data |
| `n_iter` (in fit) | EM iterations | 50–100; stop when log-likelihood plateaus |

## 9. Implementation Notes
- We implement the Forward algorithm (evaluation), Backward algorithm (smoothing), and Viterbi algorithm (decoding).
- Log probabilities are used in Viterbi to avoid underflow.
- The Baum-Welch algorithm (EM) iteratively re-estimates A, B, and π using the forward and backward probabilities.
- Numerical stability: small epsilon (1e-16) is added to log computations to avoid log(0).
- The implementation assumes discrete (multinomial) observations.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Weather HMM (2 states, 3 observations)
  Forward: log P(O|model) = -14.723
  Viterbi path: ['Sunny', 'Sunny', 'Rainy', 'Rainy', ...]
```

## 11. Interview Q&A

**Q1: What are the three fundamental problems HMMs solve?**
> (1) **Evaluation** (Forward): probability of an observation sequence given the model. (2) **Decoding** (Viterbi): most likely state sequence. (3) **Learning** (Baum-Welch): estimate model parameters from data.

**Q2: Why does Viterbi use log probabilities?**
> The probabilities along a long sequence become extremely small, causing floating-point underflow. Working in log space converts multiplications to additions and keeps values in a representable range.

**Q3: What's the difference between Forward-Backward and Viterbi?**
> Forward-Backward computes the marginal probability of each state at each time step (smoothing). Viterbi finds the single most likely complete state sequence (global path). They may give different results for individual positions.

**Q4: What are the limitations of the Markov assumption in HMMs?**
> The first-order Markov assumption (state depends only on the previous state) limits the model's ability to capture long-range dependencies. MEMMs and CRFs relax this by allowing features that depend on multiple previous states or observations.

**Q5: How would you handle continuous observations in an HMM?**
> Use a Gaussian HMM (or Gaussian Mixture Model HMM) where the emission probabilities are continuous densities. This is common in speech recognition and time-series analysis.

## 12. Further Reading
- "A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition" by Rabiner (1989)
- Chapter 17 of "Speech and Language Processing" by Jurafsky & Martin
- Wikipedia: Hidden Markov Model — https://en.wikipedia.org/wiki/Hidden_Markov_model
