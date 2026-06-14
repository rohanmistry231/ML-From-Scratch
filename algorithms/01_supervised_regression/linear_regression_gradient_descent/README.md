# Linear Regression (Gradient Descent)

> **Category:** Supervised Learning — Regression

---

## 1. One-Line Summary
Same linear regression model as the Normal Equation version, but finds the optimal weights iteratively by repeatedly stepping in the direction that reduces the error fastest.

## 2. Intuition
Imagine you're blindfolded on a hilly landscape and need to reach the lowest valley. You can feel the slope under your feet. At each step, you move downhill in the steepest direction. That's gradient descent — you keep stepping until the ground levels out and you've reached the bottom (minimum loss).

The "gradient" tells you which direction is downhill, and the "learning rate" controls how big each step is — too big and you overshoot the valley, too small and it takes forever.

## 3. The Math

**Model:** ŷ = Xθ (same as Normal Equation)

**Loss function:**

$$J(\theta) = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2$$

**Gradient of J with respect to θ:**

$$\nabla J = \frac{2}{n} X^T(X\theta - y)$$

**Update rule:**

$$\theta := \theta - \alpha \cdot \nabla J$$

| Symbol | Meaning |
|--------|---------|
| α | Learning rate (step size) |
| ∇J | Gradient — direction of steepest ascent |
| := | "update" (new value replaces old) |

## 4. Pseudocode
```
function fit(X, y, learning_rate, n_iterations):
    1. Add bias column to X
    2. Initialize θ randomly (small values)
    3. For i = 1 to n_iterations:
        a. y_pred = X · θ
        b. gradient = (2/n) * X^T · (y_pred - y)
        c. θ = θ - learning_rate * gradient
        d. (optional) record loss for convergence plot
    4. Store θ

function predict(X_new):
    1. Add bias column to X_new
    2. Return X_new · θ
```

## 5. Assumptions & When to Use
- Same assumptions as linear regression (linearity, independence, etc.).
- **Use over Normal Equation when:** you have many features (> ~10K), very large datasets, or when you want to extend to online/streaming learning.
- Requires **feature scaling** for fast convergence — otherwise elongated loss surface causes zigzag updates.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Scales to large feature sets (no matrix inversion) | Requires tuning learning rate and iterations |
| Can be extended to online learning (SGD) | Needs feature scaling |
| Works with any differentiable loss function | May converge to local minima for non-convex losses |
| Memory efficient — processes data in batches | Slower than Normal Equation for small datasets |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training (per iteration) | O(nm) — one matrix multiply | O(m) for the gradient |
| Total training | O(nm × iterations) | O(m) |
| Prediction | O(nm) | O(n) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` | Step size per update | Start with 0.01; if loss diverges → lower it; if convergence is slow → raise it. Try: 0.001, 0.01, 0.1 |
| `n_iterations` | How many update steps | Plot loss_history; stop when the curve flattens. 500–5000 is typical. |
| `fit_intercept` | Whether to learn a bias | Almost always True |

## 9. Implementation Notes
- Weights initialized to small random values (not zeros) to break symmetry in multi-feature settings.
- `loss_history_` records MSE at every iteration so you can plot convergence curves and diagnose learning rate issues.
- The gradient is computed on the full training set each iteration (batch gradient descent). For SGD/mini-batch variants, see the optimization category.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Learned intercept: ~4.0
  Learned slope:     ~3.0
  Test MSE:  ~0.25
  Test R²:   ~0.92
```

## 11. Interview Q&A

**Q1: How do you choose the learning rate?**
> Start with 0.01. If the loss oscillates or explodes, reduce it. If convergence is too slow, increase it. In practice, use a learning rate schedule or adaptive methods (Adam). A common diagnostic is plotting loss vs. iteration.

**Q2: What happens if the learning rate is too high? Too low?**
> Too high: the loss diverges — gradient steps overshoot the minimum. Too low: convergence is extremely slow; the model might never reach the optimum in a reasonable number of iterations.

**Q3: Why is feature scaling important for gradient descent?**
> Unscaled features create an elongated loss surface. The gradient oscillates back and forth across the narrow dimension instead of heading straight to the minimum. Scaling makes the surface more spherical, allowing faster, smoother convergence.

**Q4: How do you know when gradient descent has converged?**
> When the change in loss between iterations becomes very small (below a threshold like 1e-6), or when a maximum number of iterations is reached. Plotting the loss curve is the most reliable check.

**Q5: What's the difference between batch, mini-batch, and stochastic GD?**
> Batch GD computes the gradient using the entire dataset (stable but slow). SGD uses one random sample (fast but noisy). Mini-batch uses a small subset (balance of speed and stability). All converge to the same solution for convex problems.

## 12. Further Reading
- Sebastian Ruder: "An overview of gradient descent optimization algorithms" — https://ruder.io/optimizing-gradient-descent/
- Andrew Ng's Machine Learning Coursera — Week 1, Gradient Descent
- Chapter 4 of "Hands-On Machine Learning" by Aurélien Géron
