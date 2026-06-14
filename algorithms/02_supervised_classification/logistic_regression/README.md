# Logistic Regression

> **Category:** Supervised Learning — Classification

---

## 1. One-Line Summary
Logistic Regression models the probability that a sample belongs to a class using a logistic (sigmoid) function for binary cases or a softmax function for multiclass, trained by minimizing cross-entropy loss via gradient descent.

## 2. Intuition
Despite its name, logistic regression is a classification algorithm. It fits a decision boundary between classes. For binary classification, it passes the linear combination of features through a sigmoid to squash the output to a probability between 0 and 1. The decision boundary is where the probability crosses 0.5.

For multiclass, softmax generalizes this to multiple classes by producing a probability distribution over all classes that sums to 1.

## 3. The Math

**Binary:**
$$\hat{y} = \sigma(X\theta) \quad \text{where} \quad \sigma(z) = \frac{1}{1 + e^{-z}}$$

**Loss (Binary Cross-Entropy):**
$$J(\theta) = -\frac{1}{n}\sum_{i=1}^n \left[y_i\log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\right]$$

**Multiclass (Softmax):**
$$P(y=k|x) = \frac{e^{X\theta_k}}{\sum_{j=1}^K e^{X\theta_j}}$$

**Gradient (binary):**
$$\nabla J = \frac{1}{n}X^T(\hat{y} - y) + \lambda\theta$$

## 4. Pseudocode
```
function fit(X, y):
    1. Add bias column if fit_intercept
    2. Initialize weights to zeros
    3. For each iteration:
        a. Compute logits = X · θ
        b. Apply sigmoid (binary) or softmax (multiclass)
        c. Compute error = prediction - true
        d. Compute gradient = (X^T · error) / n + reg * θ
        e. Update θ -= lr * gradient
    4. Store θ

function predict(X):
    1. Add bias column
    2. Compute probabilities
    3. Return class with highest probability
```

## 5. Assumptions & When to Use
- **Binary/multiclass target** with approximately linear decision boundary.
- **Features should be roughly independent** — correlated features inflate variance.
- **Large enough samples** for reliable MLE estimates.
- Works well when classes are roughly separable by a linear boundary.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Outputs well-calibrated probabilities | Assumes linear decision boundary |
| Efficient to train (convex loss) | Can overfit with high-dimensional data |
| Easy to interpret (coefficients = log-odds) | Struggles with complex nonlinear patterns |
| Extends naturally to multiclass | Sensitive to feature scaling |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training (per iter) | O(n × m) | O(m) or O(m × k) |
| Prediction | O(n × m) | O(n) or O(n × k) |

where n = samples, m = features, k = classes.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` | Step size for gradient descent | 0.01–0.5; use smaller for many features |
| `n_iter` | Number of GD iterations | 1000–10000; increase until loss stabilizes |
| `reg_strength` | L2 regularization penalty | 0 (none) to 1.0; use cross-validation |
| `fit_intercept` | Whether to learn a bias term | Almost always True |

## 9. Implementation Notes
- We use `utils.activations.sigmoid` and `utils.activations.softmax` for activation.
- The model auto-detects binary vs multiclass by counting unique labels.
- Multiclass uses one-vs-all softmax with categorical cross-entropy.
- L2 regularization is applied to all weights except the bias.
- Features should be standardized for faster convergence.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Binary Classification
  Test accuracy:  ~0.90–0.95
  [sklearn] accuracy:  ~0.90–0.95
  ✅ Results match sklearn!

  Multiclass Classification (3 classes, softmax)
  Test accuracy:  ~0.85–0.95
  [sklearn] accuracy:  ~0.85–0.95
  ✅ Results match sklearn!
```

## 11. Interview Q&A

**Q1: Why is logistic regression called "regression" if it's used for classification?**
> It's a regression on the log-odds (logit) of the probability: log(p/(1-p)) = Xθ. The model regresses the log-odds linearly, so the name stuck even though we threshold the output for classification.

**Q2: How does logistic regression handle multiclass?**
> Two main approaches: One-vs-Rest (OvR) trains k binary classifiers, or Softmax/Multinomial regression uses the softmax function to produce a probability distribution over all classes simultaneously. Our implementation uses a unified softmax approach.

**Q3: Why is cross-entropy used instead of MSE for logistic regression?**
> MSE with sigmoid creates a non-convex optimization landscape (many local minima). Cross-entropy is convex for logistic regression, guaranteeing that gradient descent finds the global optimum.

**Q4: What happens if classes are perfectly separable?**
> Logistic regression can push weights toward infinity (no unique solution). Regularization (L2) prevents this by penalizing large weights.

**Q5: Why should features be scaled for logistic regression?**
> Gradient descent converges faster with scaled features because the loss surface is more spherical. Unlike the Normal Equation, scaling affects the solution path for regularized logistic regression.

## 12. Further Reading
- Andrew Ng's CS229 — Logistic Regression lecture notes
- Chapter 4 of "Hands-On Machine Learning" by Aurélien Géron
- Wikipedia: Logistic Regression — https://en.wikipedia.org/wiki/Logistic_regression
- "The Elements of Statistical Learning" by Hastie et al. — Chapter 4
