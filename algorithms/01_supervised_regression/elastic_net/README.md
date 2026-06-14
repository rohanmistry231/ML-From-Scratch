# Elastic Net Regression

> **Category:** Supervised Learning — Regression

---

## 1. One-Line Summary
Elastic Net combines L1 (Lasso) and L2 (Ridge) penalties, giving you feature selection *and* stable handling of correlated features in one model.

## 2. Intuition
Lasso is great at dropping irrelevant features, but it's erratic when features are correlated — it randomly picks one and drops the others. Ridge handles correlation well but never drops anything. Elastic Net says: "What if we use *both* penalties?"

The L1 part zeroes out noise features. The L2 part keeps correlated features together (if one is useful, so is its correlated partner). You get a sparse model that doesn't arbitrarily discard useful information.

Think of it as a team hiring process: L1 is the strict filter ("cut anyone who doesn't prove their worth"), L2 is the fairness rule ("if two candidates are equally good, keep both"). Together, they produce the best team.

## 3. The Math

**Loss function:**

$$J(\theta) = \frac{1}{2n} ||X\theta - y||^2 + \alpha \left[ r ||\theta||_1 + \frac{1-r}{2} ||\theta||^2 \right]$$

where r = `l1_ratio` controls the mix.

**Coordinate descent update for feature j:**

$$\theta_j = \frac{S(\rho_j, \; n \alpha r)}{||X_j||^2 + n \alpha (1-r)}$$

| Symbol | Meaning |
|--------|---------|
| r (l1_ratio) | Balance between L1 and L2. r=1 is Lasso, r=0 is Ridge |
| S(·) | Soft-thresholding operator (same as Lasso) |
| numerator | L1 sparsity via soft threshold |
| denominator | L2 shrinkage via added penalty |

## 4. Pseudocode
```
function fit(X, y, alpha, l1_ratio):
    1. Standardize X, center y
    2. Initialize θ = 0
    3. Compute l1_penalty = n * α * l1_ratio
    4. Compute l2_penalty = n * α * (1 - l1_ratio)
    5. Repeat until convergence:
        For each feature j:
            a. residual = y - X·θ + X_j·θ_j
            b. ρ_j = X_j^T · residual
            c. θ_j = soft_threshold(ρ_j, l1_penalty) / (||X_j||² + l2_penalty)
    6. Convert weights back to original scale
```

## 5. Assumptions & When to Use
- Same as linear regression.
- **Use when:** you have many features, some are correlated, and some are noise.
- **Use when:** Lasso is too aggressive (drops correlated features) and Ridge keeps too many.
- Standard choice for high-dimensional problems in practice.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Feature selection (from L1) | Two hyperparameters to tune (α and l1_ratio) |
| Handles correlated features (from L2) | No closed-form solution |
| Groups correlated features instead of picking one | Slightly slower than pure Lasso due to L2 term |
| Generalizes both Ridge and Lasso | Requires standardized features |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Per iteration | O(nm) | O(m) |
| Training | O(nm × iterations) | O(nm) |
| Prediction | O(nm) | O(n) |

Same as Lasso — the L2 term adds negligible overhead.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `alpha` | Overall regularization strength | Cross-validation. Log scale: 0.001 to 10 |
| `l1_ratio` | L1 vs L2 mix (0 to 1) | Start at 0.5. Try: 0.1, 0.3, 0.5, 0.7, 0.9. Use grid search with CV. |
| `n_iterations` | Max iterations | 1000–5000 |
| `tol` | Convergence threshold | 1e-4 default |

## 9. Implementation Notes
- The coordinate descent update naturally combines both penalties: soft-threshold in the numerator (L1) and extra term in the denominator (L2).
- Features are standardized internally so both penalties apply fairly, then coefficients are transformed back to the original scale.
- Setting l1_ratio=1.0 recovers pure Lasso; l1_ratio≈0 recovers Ridge (exact 0 causes division issues, so use a small value like 0.001).

## 10. How to Run
```bash
python example.py
```

## 11. Interview Q&A

**Q1: Why would you choose Elastic Net over Lasso or Ridge alone?**
> When features are correlated AND you want sparsity. Lasso arbitrarily drops correlated features; Ridge keeps everything. Elastic Net groups correlated features (via L2) while still zeroing out noise (via L1).

**Q2: What does the l1_ratio parameter control?**
> It controls the blend between L1 and L2 penalties. l1_ratio=1 is pure Lasso, l1_ratio=0 is pure Ridge, 0.5 is an equal mix. In practice, even a small L2 component (l1_ratio=0.9) stabilizes Lasso significantly.

**Q3: How do you tune both α and l1_ratio efficiently?**
> Use a 2D grid search with cross-validation. Alternatively, fix l1_ratio at a few values (0.1, 0.5, 0.9) and run an α path for each. The `glmnet` approach computes the full regularization path efficiently.

**Q4: What is the "grouping effect" of Elastic Net?**
> When features are highly correlated, Elastic Net tends to give them similar (nonzero) weights, rather than arbitrarily picking one (Lasso). This was proven in the original Zou & Hastie paper and is the main theoretical advantage over Lasso.

**Q5: In production, which regularization method is the default starting point?**
> Elastic Net with l1_ratio=0.5 is a safe default because it degrades gracefully — if the data needs Lasso-like sparsity, the CV will push l1_ratio higher; if Ridge is better, it'll push lower. It's the "don't know? start here" choice.

## 12. Further Reading
- Zou & Hastie (2005): "Regularization and Variable Selection via the Elastic Net" — the original paper
- Hastie, Tibshirani, Friedman — "Elements of Statistical Learning," Ch. 18.4
- scikit-learn documentation: Elastic Net — https://scikit-learn.org/stable/modules/linear_model.html#elastic-net
