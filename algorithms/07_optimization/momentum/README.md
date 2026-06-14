# Gradient Descent with Momentum

> **Category:** Optimization Algorithms

---

## 1. One-Line Summary
Momentum accelerates gradient descent by accumulating a velocity vector in directions of persistent gradient, smoothing the update path and escaping small noisy gradients.

## 2. Intuition
Imagine rolling a ball down a hill. The ball doesn't just stop at every little bump — it builds momentum from the consistent downward slope, rolling through small irregularities and speeding up in uniform directions.

In optimisation, vanilla gradient descent is like a friction-heavy cart that stops and re-aims at every step. Momentum adds a "velocity" term: if the gradient keeps pointing in the same direction, the step gets bigger and bigger. If the gradient oscillates, the velocity averages out and damps the oscillation.

## 3. The Math

**Velocity update:**

$$v_{t} = \gamma \cdot v_{t-1} + \eta \cdot \nabla J(\theta_t)$$

**Parameter update:**

$$\theta_{t+1} = \theta_t - v_t$$

| Symbol | Meaning |
|--------|---------|
| v_t | Velocity at step t (same shape as θ) |
| γ | Momentum coefficient (typically 0.9–0.99) |
| η | Learning rate |
| ∇J(θ_t) | Gradient of the loss at current parameters |

## 4. Pseudocode
```
initialise θ = 0, v = 0
for each step:
    compute gradient g = ∇J(θ)
    v = γ * v + η * g
    θ = θ - v
```

## 5. Assumptions & When to Use
- **Loss function is differentiable** and potentially has ravines or small noisy gradients.
- **Best when:** the loss surface has long, narrow valleys (ravines) where vanilla GD zigzags. Momentum smooths this out.
- **Not ideal for:** problems where gradients change direction very frequently (momentum can overshoot).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Faster convergence than vanilla GD in ravines | Adds an extra hyperparameter (γ) to tune |
| Dampens oscillations in high-curvature directions | Can overshoot the minimum if momentum is too high |
| Simple to implement — just one extra state variable | May need momentum scheduling (warm-up, then decay) |
| Well-understood theoretically | Less effective on very noisy gradients than Adam |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| One step | O(m) | O(m) for velocity + O(m) for params |
| Prediction | O(n · m) | O(n) |

where m = number of parameters. The velocity buffer doubles the parameter memory.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` (η) | Step size multiplier | Usually smaller than vanilla GD. Start with 0.01–0.1. |
| `momentum` (γ) | How much past velocity to retain | Common: 0.9. Higher (0.99) = more smoothing, risk of overshoot. Lower (0.5) = less acceleration. |

## 9. Implementation Notes
- The velocity is initialised to zeros (same shape as the parameter vector) on the first call to `step()`.
- Some implementations apply the learning rate to the velocity after adding the gradient: `v = γ·v + g` then `θ -= η·v`. Our implementation multiplies η into the gradient before velocity accumulation for simplicity — both forms are equivalent with appropriate η scaling.
- The velocity acts as a low-pass filter on the gradients, averaging out high-frequency oscillations.
- `reset()` clears the velocity buffer, which is useful when starting a new training run.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
=======================================================
  Gradient Descent with Momentum — Linear Regression
=======================================================
  Epoch  20  |  Loss: 0.426559
  Epoch  40  |  Loss: 0.268633
  Epoch  60  |  Loss: 0.266323
  Epoch  80  |  Loss: 0.266305
  Epoch 100  |  Loss: 0.266305

  True:      y = 4 + 3.0x
  Learned:   y = 4.0535 + 2.7558x
  Test MSE:  0.267701
  [sklearn]  Intercept: 4.0535, Coef: 2.7558, MSE: 0.267701
  ✅ Momentum result matches sklearn closely!
```

## 11. Interview Q&A

**Q1: How does momentum help with ravines in the loss surface?**
> Ravines have steep curvature in one direction and gentle in another. Vanilla GD zigzags across the steep direction. Momentum averages out these oscillations, allowing larger effective steps in the gentle (useful) direction.

**Q2: What happens if the momentum coefficient γ is too high?**
> The velocity grows too large and the optimiser may overshoot the minimum, potentially causing divergence. The loss may oscillate wildly around the optimum without settling.

**Q3: What is "Nesterov Accelerated Gradient" (NAG)?**
> NAG is a variant that computes the gradient at the "look-ahead" position `θ - γ·v` rather than the current position. This correction prevents overshooting and often yields faster convergence. It's sometimes called "Momentum with foresight."

**Q4: How is momentum different from adaptive methods like RMSProp?**
> Momentum builds velocity in gradient direction — it smooths the direction of travel. RMSProp adapts the step size per parameter based on gradient magnitude — it normalises the step length. They address different problems and can be combined (as in Adam).

**Q5: Does momentum guarantee faster convergence on convex problems?**
> For convex quadratics, momentum can achieve the optimal convergence rate O(1/t²) vs. vanilla GD's O(1/t). In practice, the speedup is significant on ill-conditioned problems.

## 12. Further Reading
- "On the importance of initialization and momentum in deep learning" — Sutskever et al., ICML 2013
- Chapter 8 of "Deep Learning" by Goodfellow, Bengio, Courville
- Distill.pub — "Why Momentum Really Works" (https://distill.pub/2017/momentum/)
