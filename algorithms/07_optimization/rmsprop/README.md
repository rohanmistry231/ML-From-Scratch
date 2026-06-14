# RMSProp

> **Category:** Optimization Algorithms

---

## 1. One-Line Summary
RMSProp (Root Mean Square Propagation) adapts the learning rate per parameter by dividing it by the root-mean-square of recent gradients, providing stable updates even when gradient magnitudes vary widely.

## 2. Intuition
Some parameters need big steps (gentle slope), others need tiny steps (steep slope). Vanilla GD uses the same learning rate everywhere, making it hard to choose a good single value.

RMSProp keeps a running average of each parameter's squared gradient. If a parameter has seen large gradients recently, its step shrinks. If it has seen small gradients, its step grows. This "per-parameter normalisation" lets you use a single global learning rate while each parameter effectively gets its own adaptive rate.

## 3. The Math

**Cache (running average of squared gradients):**

$$s_t = \beta \cdot s_{t-1} + (1 - \beta) \cdot (\nabla J(\theta_t))^2$$

**Parameter update:**

$$\theta_{t+1} = \theta_t - \frac{\eta}{\sqrt{s_t} + \varepsilon} \cdot \nabla J(\theta_t)$$

| Symbol | Meaning |
|--------|---------|
| s_t | Running average of squared gradients (same shape as θ) |
| β | Decay rate of the moving average (typically 0.9) |
| η | Global learning rate |
| ε | Small constant for numerical stability (1e-8) |
| ∇J(θ_t) | Gradient of the loss at current parameters |

## 4. Pseudocode
```
initialise θ = 0, s = 0
for each step:
    compute gradient g = ∇J(θ)
    s = β * s + (1 - β) * g²
    θ = θ - η * g / (√s + ε)
```

## 5. Assumptions & When to Use
- **Loss function is differentiable** with potentially varying gradient magnitudes across parameters.
- **Best when:** you have a non-stationary objective, noisy gradients, or when choosing a single good learning rate is difficult.
- **Not ideal for:** problems where gradients are already well-scaled (vanilla GD suffices) or when you need bias-corrected moment estimates (use Adam).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Per-parameter adaptive learning rates | Accumulates squared gradients only (no gradient smoothing) |
| Works well with non-stationary objectives (RMSProp was designed for online/RMS) | Can be sensitive to the β hyperparameter |
| Less sensitive to the global learning rate choice than vanilla GD | The running average can become very small, causing large steps (use ε) |
| Simple to implement — just one cache variable | No bias correction for early steps (unlike Adam) |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| One step | O(m) | O(m) for cache + O(m) for params |
| Prediction | O(n · m) | O(n) |

where m = number of parameters. The cache doubles the parameter memory.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` (η) | Global step size | Start with the default 0.001. Scale up/down by 10×. |
| `beta` (β) | Decay rate for the squared gradient average | Default 0.9. Higher = longer memory (smoother but less adaptive). |
| `epsilon` (ε) | Fudge factor to avoid division by zero | Leave at 1e-8. Increase if you see NaN gradients. |

## 9. Implementation Notes
- The cache `s` is initialised to zeros (same shape as parameters) on the first step.
- The update divides `η·g` by `√(s + ε)`. This element-wise division normalises each parameter's step.
- The cache is a moving average with decay β, weighting recent gradients more heavily than older ones.
- RMSProp was first proposed in Geoffrey Hinton's Coursera lecture; it was designed to solve Adagrad's problem of monotonically decreasing learning rates.
- `reset()` clears the cache, which is useful when restarting training.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
=======================================================
  RMSProp — Linear Regression
=======================================================
  Epoch 100  |  Loss: 0.250880
  Epoch 200  |  Loss: 0.260877
  Epoch 300  |  Loss: 0.261296
  Epoch 400  |  Loss: 0.261298
  Epoch 500  |  Loss: 0.261298

  True:      y = 4.0 + 3.0x
  Learned:   y = 4.0142 + 2.9222x
  Test MSE:  0.172886
  [sklearn]  Intercept: 4.0535, Coef: 2.7558, MSE: 0.267701
  ✅ RMSProp result matches sklearn closely!
```

## 11. Interview Q&A

**Q1: How does RMSProp differ from Adagrad?**
> Adagrad accumulates all past squared gradients, causing the learning rate to shrink to zero over time (monotonic decay). RMSProp uses a moving average (β · s + (1−β)·g²), so old gradients are forgotten and the learning rate does not vanish.

**Q2: Why does RMSProp use √s in the denominator instead of s?**
> Taking the square root converts variance to standard deviation (RMS), which has the same units as the gradient. This ensures the effective step size `η·g / RMS(g)` has the right scale.

**Q3: What happens if ε is too small?**
> If the cache s becomes very small (early steps or zero-gradient regions), dividing by √s + ε can produce very large updates. ε prevents division by zero. If you see NaN values, increase ε.

**Q4: Is RMSProp better than vanilla GD for all problems?**
> No. For convex problems with well-conditioned gradients, vanilla GD with a tuned learning rate is often faster and simpler. RMSProp shines on ill-conditioned problems, deep networks, and noisy gradients.

**Q5: How was RMSProp discovered?**
> RMSProp was introduced by Geoffrey Hinton in his Coursera lecture "Neural Networks for Machine Learning" (2012). It was a practical fix for Adagrad's diminishing learning rates and became a foundation for Adam.

## 12. Further Reading
- "RMSProp" — Geoffrey Hinton, Coursera Lecture 6e (2012)
- Chapter 8 of "Deep Learning" by Goodfellow, Bengio, Courville
- Wikipedia: Stochastic Gradient Descent (Variants) — https://en.wikipedia.org/wiki/Stochastic_gradient_descent
