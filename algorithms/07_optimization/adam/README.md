# Adam Optimizer

> **Category:** Optimization Algorithms

---

## 1. One-Line Summary
Adam (Adaptive Moment Estimation) combines Momentum and RMSProp by maintaining running averages of both the gradient (first moment) and its square (second moment), with bias correction for stable adaptive learning rates.

## 2. Intuition
Momentum is like a ball rolling downhill that builds speed in consistent directions. RMSProp is like a pair of glasses that individually adjusts how far you step based on how bumpy each direction is.

Adam puts these together: it tracks both the average gradient direction (like Momentum) and the average gradient magnitude (like RMSProp), then applies bias correction to compensate for starting at zero. The result is a robust, general-purpose optimiser that works well on a wide range of problems with minimal tuning.

## 3. The Math

**Biased first moment estimate (mean of gradients):**

$$m_t = \beta_1 \cdot m_{t-1} + (1 - \beta_1) \cdot g_t$$

**Biased second moment estimate (uncentred variance):**

$$v_t = \beta_2 \cdot v_{t-1} + (1 - \beta_2) \cdot g_t^2$$

**Bias correction:**

$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

**Parameter update:**

$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{\hat{v}_t} + \varepsilon} \cdot \hat{m}_t$$

| Symbol | Meaning |
|--------|---------|
| m_t | First moment (mean) of gradients |
| v_t | Second moment (uncentred variance) of gradients |
| β₁ | Decay rate for first moment (default 0.9) |
| β₂ | Decay rate for second moment (default 0.999) |
| η | Learning rate (default 0.001) |
| ε | Numerical stability constant (default 1e-8) |
| t | Timestep counter (used for bias correction) |

## 4. Pseudocode
```
initialise θ = 0, m = 0, v = 0, t = 0
for each step:
    t = t + 1
    compute gradient g = ∇J(θ)
    m = β₁ * m + (1 - β₁) * g
    v = β₂ * v + (1 - β₂) * g²
    m̂ = m / (1 - β₁ᵗ)
    v̂ = v / (1 - β₂ᵗ)
    θ = θ - η * m̂ / (√v̂ + ε)
```

## 5. Assumptions & When to Use
- **Loss function is differentiable** with potentially noisy or ill-scaled gradients.
- **Best when:** you want a robust, general-purpose optimiser that works well out of the box across many tasks (deep learning, logistic regression, etc.).
- **Not ideal for:** problems where simple SGD with momentum generalises better (some vision tasks) or when you need strict convergence guarantees for convex problems.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Combines benefits of Momentum + RMSProp | Tracks two state variables per parameter (2× memory) |
| Bias correction prevents cold-start issues | Can sometimes generalise worse than SGD with momentum |
| Works well out-of-the-box with default hyperparameters | The per-parameter adaptive rates can lead to sharp minima |
| Handles sparse gradients (NLP, embeddings) naturally | Four hyperparameters to potentially tune |
| Very popular and well-tested across domains | Not guaranteed to converge for all non-convex problems |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| One step | O(m) | O(2m) for m + v + O(m) for params = 3× memory |
| Prediction | O(n · m) | O(n) |

where m = number of parameters. Adam stores two additional arrays.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` (η) | Global step size | Default 0.001 works well. Try 0.0001–0.01. |
| `beta1` (β₁) | Decay for gradient mean (momentum) | Default 0.9. Higher = smoother gradient direction. |
| `beta2` (β₂) | Decay for gradient variance (RMS) | Default 0.999. Lower = more responsive to recent variance. |
| `epsilon` (ε) | Numerical stability | Default 1e-8. Increase if you see NaN. |

## 9. Implementation Notes
- Both m and v are initialised to zeros on the first step.
- Bias correction (`1 - β₁ᵗ`, `1 - β₂ᵗ`) is critical: without it, early steps would be biased toward zero because m and v start at zero.
- The denominator uses `√v̂ + ε` (not `√(v̂ + ε)`). This matches the original paper.
- The timestep counter `t` is incremented on every `step()` call and used for bias correction.
- `reset()` clears m, v, and t, which is essential when starting a fresh training run.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
=======================================================
  Adam Optimizer — Linear Regression
=======================================================
  Epoch  40  |  Loss: 0.670673
  Epoch  80  |  Loss: 0.329864
  Epoch 120  |  Loss: 0.286933
  Epoch 160  |  Loss: 0.268941
  Epoch 200  |  Loss: 0.259032

  True:      y = 4.0 + 3.0x
  Learned:   y = 3.8984 + 3.1180x
  Test MSE:  0.166109
  [sklearn]  Intercept: 4.0535, Coef: 2.7558, MSE: 0.267701
  ✅ Adam result matches sklearn closely!
```

## 11. Interview Q&A

**Q1: What is the purpose of bias correction in Adam?**
> Since m and v are initialised to zero, early estimates are biased toward zero (especially for β₂ close to 1). Bias correction divides by (1 − βᵗ) to compensate. As t grows, the correction factor approaches 1 and becomes negligible.

**Q2: Why does Adam have two decay rates (β₁ and β₂)?**
> They serve different purposes: β₁ decays the first moment (mean gradient — direction), and β₂ decays the second moment (uncentred variance — scale). Using β₂ close to 1.0 gives a long memory of gradient magnitudes, while a lower β₁ (0.9) makes momentum more responsive.

**Q3: When would you use Adam vs. SGD with momentum?**
> Adam is generally easier to tune and works well on NLP, speech, and recommendation systems. SGD with momentum (and proper schedule) can achieve better generalisation on some computer vision tasks. AdamW (Adam with decoupled weight decay) is a popular modern variant.

**Q4: What does the "adaptive" in Adaptive Moment Estimation refer to?**
> "Adaptive" refers to the per-parameter learning rates. Because each parameter's step is normalised by √v̂, parameters with large gradients receive smaller steps and vice versa — adapting the learning rate to each parameter's history.

**Q5: Is Adam guaranteed to converge?**
> For convex problems, Adam with appropriate hyperparameters converges. For non-convex problems (deep learning), there's no formal guarantee, but it works very well in practice. Some later papers (Reddi et al., 2018) proposed AMSGrad to fix convergence issues in degenerate cases.

## 12. Further Reading
- "Adam: A Method for Stochastic Optimization" — Kingma & Ba, ICLR 2015
- "On the Convergence of Adam and Beyond" — Reddi, Kale, Kumar (AMSGrad), ICLR 2018
- Chapter 8 of "Deep Learning" by Goodfellow, Bengio, Courville
- Distill.pub — "Optimization for Deep Learning" (https://distill.pub/2017/momentum/)
