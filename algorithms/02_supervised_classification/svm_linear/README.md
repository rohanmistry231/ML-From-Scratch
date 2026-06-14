# Support Vector Machine (Linear Kernel)

> **Category:** Supervised Learning — Classification

---

## 1. One-Line Summary
A linear SVM finds the hyperplane that maximizes the margin between two classes, formulated as a hinge-loss minimization with L2 regularization, solved via subgradient descent.

## 2. Intuition
Imagine you have two groups of points and want to draw a line between them. Instead of just any separating line, SVM finds the line that has the **maximum distance (margin)** to the nearest points of each class. These nearest points are called **support vectors** — they "support" the margin.

A larger margin generally leads to better generalization. The SVM trades off between making the margin wide (regularization) and minimizing misclassifications.

## 3. The Math

**Hinge loss:**
$$L(y, \hat{y}) = \max(0, 1 - y \cdot \hat{y})$$

**Objective (primal):**
$$\min_{\theta} \frac{1}{2} \|\theta\|^2 + C \sum_{i=1}^{n} \max(0, 1 - y_i (X_i\theta + b))$$

**Subgradient:**
$$\nabla = \theta - C \cdot \sum_{i: y_i(X_i\theta) < 1} y_i X_i$$

## 4. Pseudocode
```
function fit(X, y):
    1. Map labels to {-1, +1}
    2. Add bias column if fit_intercept
    3. Initialize weights randomly
    4. For each epoch:
        a. Compute margins = y * (X · θ)
        b. Find support vectors: margin < 1
        c. Compute gradient:
            grad = θ (no reg on bias)
            grad -= C * sum(X[sv] * y[sv]) / n
        d. Update: θ -= lr * grad
    5. Store support vectors (margin <= 1)
    6. Store θ

function predict(X):
    1. Add bias column
    2. Return sign(X · θ) as {0, 1}
```

## 5. Assumptions & When to Use
- **Binary classification** with a roughly linear decision boundary.
- **Data should be standardized** — SVM is sensitive to feature scales.
- Works well when number of features is large relative to samples.
- Good for text classification (high-dimensional sparse data).
- Use kernel SVM for non-linear boundaries.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Effective in high-dimensional spaces | Doesn't produce probabilities directly |
| Maximizes margin = better generalization | Sensitive to feature scaling |
| Works well when m > n (many features, few samples) | Linear boundary only (use kernel for non-linear) |
| Regularization via C prevents overfitting | Training can be slow with large datasets |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training (per epoch) | O(n × m) | O(m) |
| Prediction | O(n × m) | O(m) |

where n = samples, m = features.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `C` | Regularization strength (inverse). Small C = wider margin (more regularization) | 0.01–100; use CV to find optimal |
| `learning_rate` | Step size for subgradient descent | 0.0001–0.1 |
| `n_iter` | Number of epochs | 1000–5000; increase until loss stabilizes |
| `fit_intercept` | Whether to learn a bias term | Almost always True |

## 9. Implementation Notes
- Uses **primal subgradient descent** — straightforward to implement but doesn't use the dual/kernel trick.
- Labels are mapped to {-1, +1} internally for the hinge loss formulation.
- The bias term is **not regularized** — we zero out its gradient component.
- Support vectors are identified as points where margin ≤ 1 (with a small tolerance).
- **StandardScaler** from utils is critical — SVM is very sensitive to feature scale.
- The `C` parameter controls the trade-off between margin width and training accuracy.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Linear SVM — From Scratch

  Test accuracy:  ~0.90–0.98
  Support vectors: ~20–60
  [sklearn] accuracy:  ~0.90–0.98
  ✅ Results match sklearn!

  Effect of C parameter (regularization strength)
  C=0.01   accuracy=~0.90  support vectors=~100
  C=0.1    accuracy=~0.93  support vectors=~80
  C=1.0    accuracy=~0.95  support vectors=~40
  C=10.0   accuracy=~0.95  support vectors=~20
```

## 11. Interview Q&A

**Q1: What is the "margin" in SVM and why is it important?**
> The margin is the distance between the decision boundary and the nearest points of any class. Maximizing the margin leads to better generalization (fewer overfitting) because a wider margin is more robust to small perturbations in the input.

**Q2: What is the difference between the primal and dual formulations of SVM?**
> The primal directly optimizes the weight vector θ. The dual introduces Lagrange multipliers α and expresses the solution as a weighted sum of support vectors. The dual is important because it allows the kernel trick — replacing dot products with kernel functions to handle non-linear boundaries.

**Q3: What happens when C is very large vs. very small?**
> Large C: Hard margin — fewer misclassifications on training data, but narrower margin and potentially more overfitting. Small C: Soft margin — wider margin tolerates more misclassifications, better generalization (assuming the data is noisy).

**Q4: Why is feature scaling important for SVM?**
> SVM is sensitive to the magnitude of features because the regularization term ‖θ‖² penalizes all features equally. If one feature has a much larger scale, its corresponding weight will be smaller, and it may be ignored. Standardization ensures all features contribute fairly.

**Q5: How do SVMs handle non-linear data?**
> By using the kernel trick (e.g., RBF or polynomial kernel). The kernel implicitly maps data to a higher-dimensional space where it becomes linearly separable, without explicitly computing the transformation. See the `svm_kernel` implementation.

## 12. Further Reading
- Andrew Ng's CS229 — Support Vector Machines lecture notes
- "The Elements of Statistical Learning" by Hastie et al. — Chapter 12
- Wikipedia: Support Vector Machine — https://en.wikipedia.org/wiki/Support_vector_machine
- Scikit-learn SVM user guide — https://scikit-learn.org/stable/modules/svm.html
