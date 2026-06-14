# Ridge Regression (L2 Regularization)

> **Category:** Supervised Learning — Regression

---

## 1. One-Line Summary
Ridge Regression is linear regression with an L2 penalty that shrinks weights toward zero, preventing overfitting and handling multicollinearity.

## 2. Intuition
Imagine you're fitting a line to noisy data with many correlated features. Without constraints, the model assigns huge positive and negative weights to correlated features (they cancel out on training data but fail on new data). Ridge says: "I'll add a *cost* for having large weights." The bigger the weights, the higher the penalty. This forces the model to spread its weight budget more evenly and produce more stable, generalizable predictions.

It's like a budget constraint — you can buy features, but each one costs proportional to its weight squared.

## 3. The Math

**Loss function:**

$$J(\theta) = \frac{1}{n} ||X\theta - y||^2 + \alpha ||\theta||^2$$

The first term is MSE (fit the data). The second term is the L2 penalty (keep weights small).

**Closed-form solution:**

$$\theta = (X^T X + \alpha I)^{-1} X^T y$$

| Symbol | Meaning |
|--------|---------|
| α (alpha) | Regularization strength — controls the penalty |
| \|\|θ\|\|² | Sum of squared weights (L2 norm squared) |
| I | Identity matrix |

## 4. Pseudocode
```
function fit(X, y, alpha):
    1. Add bias column to X
    2. Build regularization matrix R = α * I (set R[0,0] = 0 to skip bias)
    3. Compute θ = inv(X^T X + R) · X^T · y
    4. Store θ

function predict(X_new):
    1. Add bias column
    2. Return X_new · θ
```

## 5. Assumptions & When to Use
- Linear relationship between features and target.
- **Use when:** you have multicollinear features, more features than samples, or your OLS model is overfitting.
- Unlike OLS, Ridge always has a solution (the αI term guarantees invertibility).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Prevents overfitting | Never produces exactly zero weights (no feature selection) |
| Handles multicollinearity | Need to tune α |
| Always has a closed-form solution | All features are kept (less interpretable than Lasso) |
| Computationally efficient | Assumes penalty should be uniform across features |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training | O(nm² + m³) | O(m²) |
| Prediction | O(nm) | O(n) |

Same as OLS — the αI addition is free.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `alpha` | Regularization strength | Use cross-validation. Try log scale: 0.001, 0.01, 0.1, 1, 10, 100 |
| `fit_intercept` | Bias term | Almost always True. Bias should NOT be regularized. |

## 9. Implementation Notes
- The bias/intercept is excluded from regularization (reg_matrix[0,0] = 0). Penalizing the bias would shift predictions toward zero regardless of the data.
- We use `np.linalg.inv` (not `pinv`) because the αI term guarantees X^T X + αI is always invertible.
- The example demonstrates the collinearity problem: OLS produces wild weights while Ridge stabilizes them.

## 10. How to Run
```bash
python example.py
```

## 11. Interview Q&A

**Q1: What problem does Ridge regression solve that OLS doesn't?**
> Ridge handles multicollinearity (highly correlated features cause OLS weights to be unstable/huge) and overfitting (too many features relative to samples). The L2 penalty shrinks weights, stabilizing the solution.

**Q2: Why doesn't Ridge produce sparse models (zero weights)?**
> The L2 penalty (squared weights) pushes weights toward zero but never exactly to zero — the gradient of θ² is 2θ, which gets smaller as θ approaches zero. Lasso (L1) uses |θ|, whose gradient is constant, driving weights all the way to zero.

**Q3: How does α affect the bias-variance tradeoff?**
> α=0 → no regularization → high variance (overfitting). α→∞ → all weights shrink to zero → high bias (underfitting). The optimal α balances them, found via cross-validation.

**Q4: Should you standardize features before Ridge regression?**
> Yes. Ridge penalizes all weights equally. If features are on different scales, the penalty disproportionately affects large-scale features. Standardizing ensures fair regularization.

**Q5: What's the geometric interpretation of Ridge?**
> The L2 penalty constrains the weight vector to lie within a hypersphere. The OLS solution is the point on this sphere closest to the unconstrained optimum. As α increases, the sphere shrinks.

## 12. Further Reading
- Hastie, Tibshirani, Friedman — "Elements of Statistical Learning," Ch. 3.4
- Andrew Ng's CS229 — Regularization lecture
- Wikipedia: Ridge Regression — https://en.wikipedia.org/wiki/Ridge_regression
