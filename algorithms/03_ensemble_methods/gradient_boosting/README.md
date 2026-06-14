# Gradient Boosting

> **Category:** Ensemble Methods

---

## 1. One-Line Summary
Gradient Boosting builds an additive ensemble of shallow trees, each fitted to the negative gradient (residuals) of the loss function w.r.t. the current prediction, sequentially correcting errors.

## 2. Intuition
Think of assembling a team of experts to solve a problem. The first expert makes a rough prediction. The second expert looks at where the first expert went wrong (the residuals) and corrects those errors. The third expert studies the remaining errors, and so on. Each new member is focused on fixing the mistakes of the entire team so far.

Mathematically, Gradient Boosting performs *gradient descent in function space*: instead of adjusting a parameter vector, you adjust the prediction function itself by adding a weak learner that points in the direction of steepest descent of the loss.

## 3. The Math

**Initialise:** $F_0(x) = \arg\min_\gamma \sum_{i=1}^{n} L(y_i, \gamma)$ — a constant (mean for MSE, log-odds for log-loss).

**For $t = 1$ to $T$:**

1. Compute negative gradients (pseudo-residuals):
   $$r_{it} = -\left[ \frac{\partial L(y_i, F(x_i))}{\partial F(x_i)} \right]_{F = F_{t-1}}$$

2. Fit a regression tree $h_t(x)$ to $(x_i, r_{it})$.

3. Find optimal step size: $\rho_t = \arg\min_\rho \sum_{i=1}^{n} L(y_i, F_{t-1}(x_i) + \rho \cdot h_t(x_i))$

4. Update: $F_t(x) = F_{t-1}(x) + \nu \rho_t h_t(x)$ where $\nu$ is the learning rate.

**Loss functions:**

- **Regression (MSE):** $L(y, F) = \frac{1}{2}(y - F)^2$, residuals = $y - F$
- **Binary classification (Log-loss):** $L(y, F) = -[y \log(p) + (1-y) \log(1-p)]$ where $p = 1 / (1 + e^{-F})$, pseudo-residual = $y - p$

## 4. Pseudocode
```
function fit(X, y):
    1. F = constant prediction (mean or log-odds)
    2. For t = 1 to n_estimators:
        a. Compute residuals = -∂L/∂F at current F
        b. Fit regression tree h_t to residuals
        c. F += learning_rate * h_t.predict(X)

function predict(X):
    F = constant + Σ learning_rate * h_t(X)
    If regression: return F
    If classification: return sign(F) or proba from sigmoid(F)
```

## 5. Assumptions & When to Use
- Data should have smooth, learnable structure (boosting can fit almost anything given enough trees, but may overfit).
- Works well with heterogeneous features (continuous, categorical).
- **Best for:** structured/tabular data. Often the best-performing method on such data (along with Random Forest).
- Not ideal for very high-dimensional sparse data (e.g., text) — linear models or neural nets tend to work better.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| State-of-the-art accuracy on tabular data | Requires careful tuning (n_estimators, lr, max_depth) |
| Handles mixed feature types naturally | Sequential training can be slow (not parallel) |
| Can model complex non-linear relationships | Sensitive to overfitting if too many trees |
| Many loss functions available | Less interpretable than a single tree |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training | O(T × n × log(n) × p) per tree | O(T × tree_size) |
| Prediction | O(T × depth) per sample | O(T × tree_size) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_estimators` | Number of boosting stages | Increase with early stopping. Typical: 100–1000. |
| `learning_rate` | Shrinkage factor (0–1) | Lower → more trees needed, but better generalisation. Common: 0.01–0.3. |
| `max_depth` | Tree depth (typically 3–6) | Shallow trees = low variance, high bias. Tune via CV. |
| `min_samples_split` | Minimum samples to split | Prevents overfitting on small datasets. |

## 9. Implementation Notes
- For regression: MSE loss. Pseudo-residuals are simply $y - F$ (the gradient of MSE).
- For binary classification: log-loss. The initial prediction is $\log(\text{mean}(y) / (1 - \text{mean}(y)))$. Pseudo-residuals are $y - p$ where $p = \sigma(F)$.
- The learning rate shrinks each tree's contribution, creating a trade-off: lower lr + more trees ≈ improved generalisation.
- The `RegressionTree` is a simple tree storing mean values at leaves (no pruning).

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Gradient Boosting RMSE: ~0.3-0.6
  [sklearn] RMSE: ~0.3-0.6
  Gradient Boosting Accuracy: ~0.90-0.98
  [sklearn] Accuracy: ~0.90-0.98
```

## 11. Interview Q&A

**Q1: How is Gradient Boosting different from AdaBoost?**
> AdaBoost updates sample weights based on misclassification error. Gradient Boosting fits each new model to the negative gradient of any differentiable loss function. Gradient Boosting is more general — AdaBoost is a special case of Gradient Boosting with exponential loss.

**Q2: What is the role of the learning rate in Gradient Boosting?**
> The learning rate (shrinkage) scales the contribution of each tree. A lower learning rate requires more trees but often yields better generalisation by taking smaller, more careful steps toward the minimum. It's the most important regularisation parameter.

**Q3: Why are the trees in Gradient Boosting typically shallow (max_depth = 3–6)?**
> Shallow trees are weak learners with high bias but low variance. Boosting excels at reducing bias by adding many such trees. Deep trees are already low-bias and would cause the model to overfit quickly (each tree would over-correct the residuals).

**Q4: What's the difference between Gradient Boosting and Stochastic Gradient Boosting?**
> Stochastic Gradient Boosting (introduced by Friedman 2002) adds two randomisation elements: (1) subsample rows (≈ 0.5 fraction) before each tree, (2) subsample columns at each split. This reduces variance and often improves accuracy.

**Q5: How do you handle multi-class classification with Gradient Boosting?**
> For K classes, you train K separate trees per boosting round (one-against-all), each predicting the log-odds for one class. The softmax function converts the K log-odds to class probabilities. This is sometimes called "Multi-class Gradient Boosting."

## 12. Further Reading
- Friedman, J. H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine." Annals of Statistics.
- Friedman, J. H. (2002). "Stochastic Gradient Boosting."
- Chapter 10 of "The Elements of Statistical Learning" by Hastie et al.
- XGBoost / LightGBM / CatBoost papers for modern variants.
