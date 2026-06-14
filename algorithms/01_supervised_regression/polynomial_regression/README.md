# Polynomial Regression

> **Category:** Supervised Learning — Regression

---

## 1. One-Line Summary
Polynomial Regression captures non-linear relationships by expanding the original features into polynomial terms (x², x³, …) and then fitting a standard linear model in the higher-dimensional space.

## 2. Intuition
Imagine fitting a straight line to data that follows a curve — it'll always be a bad fit. Polynomial regression says: "What if we give the model *new features* — like the square and cube of x — so it has the building blocks to draw curves, not just lines?" Under the hood, it's still linear regression, but in a richer feature space.

Think of it like giving an artist more colors: the technique (linear regression) is the same, but the palette (features) is richer.

## 3. The Math

**Feature expansion for a single feature x:**

$$\phi(x) = [x, x^2, x^3, \ldots, x^d]$$

**Model:**

$$\hat{y} = \theta_0 + \theta_1 x + \theta_2 x^2 + \cdots + \theta_d x^d$$

This is linear in θ (the unknowns), so we solve with the Normal Equation:

$$\theta = (X_{poly}^T X_{poly})^{-1} X_{poly}^T y$$

| Symbol | Meaning |
|--------|---------|
| d | Degree of the polynomial |
| φ(x) | Feature transformation function |
| X_poly | The expanded feature matrix |

## 4. Pseudocode
```
function fit(X, y, degree):
    1. For each feature in X, create powers: x², x³, ..., x^degree
    2. Stack all into X_poly
    3. Add bias column
    4. Solve θ = pinv(X_poly^T · X_poly) · X_poly^T · y

function predict(X_new):
    1. Apply same polynomial expansion
    2. Return X_poly · θ
```

## 5. Assumptions & When to Use
- The relationship between features and target is well-approximated by a polynomial.
- **Use when:** a scatter plot shows a clear curve, or residuals from linear regression show a pattern.
- **Danger:** high-degree polynomials overfit badly. Always validate.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Captures non-linear patterns | High degree → overfitting |
| Simple — just feature engineering + linear regression | Number of features grows quickly with degree |
| Easy to interpret for low degrees (2, 3) | Sensitive to outliers (amplified by x^d) |
| No new learning algorithm needed | Extrapolation is wild — polynomials explode outside training range |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Feature expansion | O(n × m × d) | O(n × m × d) |
| Training (after expansion) | O(n(md)² + (md)³) | O((md)²) |
| Prediction | O(n × m × d) | O(n) |

where d = degree, m = original features, n = samples.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `degree` | Maximum polynomial power | Start with 2. Increase if underfitting, decrease if overfitting. Use cross-validation. |
| `fit_intercept` | Bias term | Almost always True |

## 9. Implementation Notes
- Our implementation generates powers of each feature independently (no cross-terms). For full interaction terms (x₁x₂, x₁²x₂), you'd need a more complex feature generator.
- We reuse the Normal Equation after expansion, keeping the code simple.
- The example demonstrates overfitting with degree=15 on a small dataset — a critical concept to understand.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Degree 1: MSE ~2.5, R² ~0.65  (underfitting)
  Degree 2: MSE ~0.25, R² ~0.96 (best fit)
  Degree 5: MSE ~0.25, R² ~0.96 (diminishing returns)
```

## 11. Interview Q&A

**Q1: Is polynomial regression a linear or non-linear model?**
> It's *linear in the parameters* (the θ values) even though it models non-linear relationships. The features are non-linear transforms of x, but the model is still a weighted sum of those features.

**Q2: How do you choose the polynomial degree?**
> Use cross-validation. Plot training and validation error vs. degree. The optimal degree is where validation error is lowest before it starts climbing (overfitting).

**Q3: What's the main risk of polynomial regression?**
> Overfitting. A degree-n polynomial can perfectly fit n+1 points, but it will oscillate wildly between them and fail on new data. This is the bias-variance tradeoff.

**Q4: How does polynomial regression relate to feature engineering?**
> It's a specific case of feature engineering — creating new features from existing ones. The same idea (transform features → linear model) underpins kernel methods, basis function expansions, and much of modern ML.

**Q5: Why is polynomial regression terrible for extrapolation?**
> Polynomials grow rapidly outside the training range. A degree-5 fit might be great between x=0 and x=10, but at x=15 it could predict y=1,000,000. The model has no knowledge of the true function beyond its training data.

## 12. Further Reading
- Chapter 4 of "Hands-On Machine Learning" by Aurélien Géron — Polynomial Regression section
- Bishop, "Pattern Recognition and Machine Learning" — Section 1.1 Polynomial Curve Fitting
- Wikipedia: Polynomial Regression — https://en.wikipedia.org/wiki/Polynomial_regression
