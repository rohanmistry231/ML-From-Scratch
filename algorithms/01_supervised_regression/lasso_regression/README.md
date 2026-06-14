# Lasso Regression (L1 Regularization)

> **Category:** Supervised Learning — Regression

---

## 1. One-Line Summary
Lasso Regression adds an L1 penalty (sum of absolute values of weights) to the loss function, which shrinks some weights to exactly zero — performing automatic feature selection.

## 2. Intuition
Imagine you have 100 features but suspect only 5 actually matter. Ridge regression would shrink all 100 weights but keep them all nonzero. Lasso is more aggressive: it says "if a feature isn't pulling its weight, I'll eliminate it entirely." The result is a sparse model where only the most important features survive.

Think of it like a budget where every feature has a fixed cost (proportional to |weight|). If a feature's benefit doesn't justify its cost, it gets cut entirely.

## 3. The Math

**Loss function:**

$$J(\theta) = \frac{1}{2n} ||X\theta - y||^2 + \alpha \sum_{j=1}^{m} |\theta_j|$$

**Why no closed-form?**
The absolute value |θ_j| is not differentiable at zero. So we use **coordinate descent**: optimize one weight at a time using the soft-thresholding operator.

**Soft-thresholding operator:**

$$S(\rho, \alpha) = \text{sign}(\rho) \cdot \max(|\rho| - \alpha, 0)$$

This is the key: when |ρ| < α, the result is exactly 0. That's where sparsity comes from.

| Symbol | Meaning |
|--------|---------|
| α | Regularization strength |
| \|\|θ\|\|₁ | L1 norm = sum of absolute values of weights |
| ρ_j | Correlation of feature j with the current residual |
| S(·) | Soft-thresholding operator |

## 4. Pseudocode
```
function fit(X, y, alpha):
    1. Standardize X, center y
    2. Initialize θ = 0
    3. Repeat until convergence:
        For each feature j = 1 to m:
            a. residual = y - X·θ + X_j·θ_j  (exclude feature j)
            b. ρ_j = X_j^T · residual
            c. θ_j = soft_threshold(ρ_j, n·α) / ||X_j||²
    4. Convert weights back to original scale
```

## 5. Assumptions & When to Use
- Same linearity assumptions as OLS.
- **Use when:** you believe many features are irrelevant and want the model to select the important ones automatically.
- **Use when:** interpretability matters — a model with 5 features is easier to explain than one with 500.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Automatic feature selection (sparse solutions) | Can be unstable when features are correlated — arbitrarily picks one |
| Interpretable — only selected features matter | No closed-form solution — needs iterative solver |
| Handles high-dimensional data (p >> n) | Selects at most n features when n < p |
| Reduces model complexity | Coordinate descent can be slow for very large problems |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Per iteration | O(nm) — one pass over all features | O(m) |
| Training | O(nm × iterations) | O(nm) |
| Prediction | O(nm), but effectively O(n × non-zero) | O(n) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `alpha` | Regularization strength | Cross-validation. Higher α → more zeros. Lasso path (try many α values) is common. |
| `n_iterations` | Max coordinate descent iterations | 1000–5000. Check convergence. |
| `tol` | Convergence tolerance | 1e-4 is standard |

## 9. Implementation Notes
- We standardize features internally before fitting, then convert weights back to the original scale. This ensures the L1 penalty treats all features equally.
- The soft-thresholding operator is the proximal gradient for L1 — it's what makes Lasso different from Ridge at a mathematical level.
- Coordinate descent updates one weight at a time while holding others fixed. It's simple, efficient, and provably convergent for Lasso.

## 10. How to Run
```bash
python example.py
```

## 11. Interview Q&A

**Q1: Why does Lasso produce exactly zero weights but Ridge doesn't?**
> It's about the geometry of the penalty. L1 (diamond constraint) has corners at the axes — the optimum often lands exactly on a corner, setting one or more weights to zero. L2 (circular constraint) is smooth — the optimum slides along the curve but never reaches an axis. Analytically, the subgradient of |θ| at zero includes zero, allowing θ to stay at zero.

**Q2: What is coordinate descent?**
> An optimization method that minimizes one variable at a time while holding the rest fixed. For Lasso, each subproblem has a closed-form solution (soft thresholding), making it efficient. One full pass through all coordinates is one iteration.

**Q3: When would you choose Lasso over Ridge?**
> When you suspect many features are irrelevant and want the model to automatically select a subset. Lasso gives a sparser, more interpretable model. If all features are somewhat useful, Ridge is usually better.

**Q4: What happens when features are highly correlated in Lasso?**
> Lasso tends to pick one feature from a correlated group and zero out the others. Which one it picks can be arbitrary and unstable. This is a known limitation — Elastic Net (L1 + L2) handles it better by grouping correlated features.

**Q5: What is the Lasso path?**
> Fitting Lasso for a sequence of α values (from large to small) and plotting how each coefficient evolves. It shows which features enter the model first (most important) and which are eliminated. The path is piecewise linear, which makes it computationally efficient.

## 12. Further Reading
- Tibshirani (1996): "Regression Shrinkage and Selection via the Lasso" — the original paper
- Hastie, Tibshirani, Friedman — "Elements of Statistical Learning," Ch. 3.4.2
- Friedman et al. — "Regularization Paths for GLMs via Coordinate Descent" (glmnet paper)
