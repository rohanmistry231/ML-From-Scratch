# Linear Regression (Normal Equation)

> **Category:** Supervised Learning — Regression

---

## 1. One-Line Summary
Linear Regression fits a straight line (or hyperplane) to data by finding weights that minimize the sum of squared errors, and the Normal Equation solves for those weights in one shot using a closed-form matrix formula.

## 2. Intuition
Imagine you have a scatter plot of house sizes vs. prices. You want to draw the "best fitting" straight line through the points. "Best" means the line that makes the total squared distance from every point to the line as small as possible.

The Normal Equation is like having a magic formula — instead of repeatedly nudging the line to fit better (gradient descent), you plug your data into one equation and get the perfect answer instantly.

Think of it like solving `2x = 10` directly (`x = 5`) vs. guessing and checking until you land on 5.

## 3. The Math

**Model:**

$$\hat{y} = X\theta$$

where `X` is the (n × m) feature matrix (with a column of ones for the bias), `θ` is the (m × 1) weight vector, and `ŷ` is the prediction.

**Loss function (Mean Squared Error):**

$$J(\theta) = \frac{1}{2n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2 = \frac{1}{2n} (X\theta - y)^T(X\theta - y)$$

**Normal Equation (setting the gradient to zero and solving):**

$$\theta = (X^T X)^{-1} X^T y$$

| Symbol | Meaning |
|--------|---------|
| X | Feature matrix (n_samples × n_features), with bias column |
| y | Target vector (n_samples,) |
| θ | Weight vector to learn |
| n | Number of training samples |
| X^T | Transpose of X |

## 4. Pseudocode
```
function fit(X, y):
    1. Prepend a column of ones to X           → X_b
    2. Compute  X_b^T · X_b                    → A  (square matrix)
    3. Compute  X_b^T · y                       → b  (vector)
    4. Solve    A · θ = b  for θ                → θ* (optimal weights)
    5. Store θ*

function predict(X_new):
    1. Prepend a column of ones to X_new        → X_b
    2. Return  X_b · θ*
```

## 5. Assumptions & When to Use
- **Linear relationship** between features and target.
- **Features are not perfectly multicollinear** (otherwise X^T X is singular). Using `pinv` handles near-singular cases gracefully.
- **Errors are normally distributed** with constant variance (for statistical inference; the prediction itself works regardless).
- **Best when:** you have a moderate number of features (< ~10,000). For very high-dimensional data, gradient descent is faster.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Exact solution — no learning rate to tune | Requires computing a matrix inverse: O(m³) |
| No iterations needed | Doesn't scale to very large feature counts |
| Deterministic — same data always gives same result | Assumes a linear relationship |
| Easy to understand and implement | Sensitive to multicollinearity |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training | O(nm² + m³) — matrix multiply + inversion | O(m²) for the X^T X matrix |
| Prediction | O(nm) — matrix-vector multiply | O(n) for the output |

where n = samples, m = features. The m³ inversion term is why this method is slow when m is large.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `fit_intercept` | Whether to add a bias column of ones | Almost always True. Set False only if your data is pre-centered. |

That's it — one of the simplest ML algorithms in terms of hyperparameters.

## 9. Implementation Notes
- We use `np.linalg.pinv` (Moore-Penrose pseudoinverse) instead of `np.linalg.inv` for numerical stability. If X^T X is near-singular (collinear features), `pinv` still returns a solution while `inv` would crash.
- The bias column is added internally so the user doesn't need to modify their data.
- Properties `intercept_` and `coef_` are provided for easy inspection, matching the scikit-learn API.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  True relationship:  y = 4 + 3x + noise
  Learned intercept:  ~4.0
  Learned slope:      ~3.0
  Test MSE:  ~0.25
  Test R²:   ~0.92
```

## 11. Interview Q&A

**Q1: What is the Normal Equation and when would you use it over gradient descent?**
> The Normal Equation θ = (X^T X)^(-1) X^T y gives the exact closed-form solution to linear regression. Use it when the number of features is small to moderate (< ~10K). For large feature sets or streaming data, gradient descent is better because the O(m³) matrix inversion becomes a bottleneck.

**Q2: What happens if features are perfectly correlated (multicollinear)?**
> X^T X becomes singular (non-invertible). The standard inverse fails. Using the pseudoinverse (`pinv`) still produces a solution, but the weights will be unstable — small data changes cause large weight swings. The fix is to remove redundant features or use regularization (Ridge).

**Q3: Does linear regression require features to be scaled/normalized?**
> For the Normal Equation, no — scaling doesn't change the solution. For gradient descent, yes — unscaled features cause the loss surface to be elongated, making convergence slow.

**Q4: What are the assumptions of linear regression?**
> (1) Linear relationship between X and y. (2) Independence of errors. (3) Homoscedasticity — constant error variance. (4) Errors are normally distributed (for inference). (5) No perfect multicollinearity.

**Q5: What's the difference between R² and MSE?**
> MSE measures the average squared prediction error (lower is better, depends on scale). R² measures the proportion of variance explained (0–1, higher is better, scale-independent). R² = 1 - (SS_res / SS_tot).

## 12. Further Reading
- Andrew Ng's Stanford CS229 Lecture Notes — Normal Equation derivation
- Chapter 4 of "Hands-On Machine Learning" by Aurélien Géron
- Wikipedia: Ordinary Least Squares — https://en.wikipedia.org/wiki/Ordinary_least_squares
