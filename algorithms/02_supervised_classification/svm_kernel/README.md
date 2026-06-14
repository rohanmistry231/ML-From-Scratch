# Support Vector Machine (Kernel)

> **Category:** Supervised Learning — Classification

---

## 1. One-Line Summary
Kernel SVM uses the kernel trick to map data into a higher-dimensional space, enabling non-linear decision boundaries by optimizing the dual formulation of the maximum-margin objective.

## 2. Intuition
Some datasets aren't linearly separable in the original feature space. But if you map them to a higher dimension (e.g., add features like x², x·y, y²), they might become linearly separable. The kernel trick achieves this without explicitly computing the higher-dimensional features — it works directly with dot products in the transformed space.

Think of it like this: you can't separate two concentric circles with a straight line, but if you add a radial feature (distance from origin), they become instantly separable.

## 3. The Math

**Kernel function (RBF):**
$$K(x, z) = \exp(-\gamma \|x - z\|^2)$$

**Kernel function (Polynomial):**
$$K(x, z) = (x \cdot z + \text{coef0})^{\text{degree}}$$

**Dual formulation:**
$$\max_{\alpha} \sum_{i=1}^n \alpha_i - \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j K(x_i, x_j)$$

**Decision function:**
$$f(x) = \sum_{i=1}^n \alpha_i y_i K(x, x_i) + b$$

## 4. Pseudocode
```
function kernel_RBF(x, z, gamma):
    Return exp(-gamma * ||x - z||²)

function fit(X, y):
    1. Map labels to {-1, +1}
    2. Compute kernel matrix K = kernel(X, X)
    3. Initialize α randomly in [0, C]
    4. For each iteration:
        a. preds = K · (α * y)
        b. gradient = 1 - y * preds
        c. α += lr * gradient
        d. Clip α to [0, C]
    5. Compute bias b from a support vector
    6. Store α, X, y, b

function predict(X):
    1. K = kernel(X, X_train)
    2. decision = K · (α * y_train) + b
    3. Return sign(decision) as {0, 1}
```

## 5. Assumptions & When to Use
- **Non-linear decision boundaries** — when linear SVM fails.
- **Binary classification** with complex patterns.
- RBF kernel works well when the data has a "cluster-like" structure.
- Polynomial kernel works well for interactions between features.
- Use RBF as the default kernel unless you have domain knowledge.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Models complex non-linear boundaries | Computationally expensive for large datasets |
| Kernel trick is elegant and efficient | Requires tuning γ, C, kernel parameters |
| RBF kernel is a universal approximator | No probability estimates |
| Support vectors give a sparse solution | Sensitive to feature scaling |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Kernel matrix | O(n² × m) | O(n²) |
| Training (per iter) | O(n²) | O(n²) |
| Prediction | O(n × m) or O(n_sv × m) | O(n) |

where n = samples, m = features. Kernel methods scale quadratically with n.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `C` | Regularization (same as linear SVM) | 0.01–100; CV to find optimal |
| `kernel` | 'rbf' or 'poly' | 'rbf' is default; 'poly' for feature interactions |
| `gamma` | RBF width (small = wide, large = tight) | 0.01–10; too large overfits |
| `degree` | Polynomial degree | 2–5; higher degrees can overfit |
| `coef0` | Polynomial constant term | 0–1; controls high vs low degree influence |
| `learning_rate` | Step size for dual gradient ascent | 0.01–0.5 |
| `n_iter` | Number of iterations | 1000–5000; check convergence |

## 9. Implementation Notes
- We use **gradient ascent on the dual objective** rather than the full SMO algorithm for simplicity.
- The dual variables α are **clamped to [0, C]** after each update to enforce the box constraint.
- The kernel matrix is precomputed at training time (O(n²)) which limits scalability.
- Two kernel functions are provided: RBF (`exp(-γ||x-z||²)`) and polynomial (`(x·z + coef0)^d`).
- The bias term b is computed from a single support vector after training.
- For large datasets, consider using the linear SVM implementation instead (scales as O(n) per epoch).

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Kernel SVM — From Scratch

  RBF Kernel SVM
  Test accuracy:  ~0.85–0.95
  Support vectors: ~50–100
  [sklearn] accuracy:  ~0.85–0.95
  ✅ Results match sklearn!

  Polynomial Kernel SVM (degree=3)
  Test accuracy:  ~0.75–0.90
  [sklearn] accuracy:  ~0.75–0.90
  ✅ Results match sklearn!
```

## 11. Interview Q&A

**Q1: What is the "kernel trick"?**
> The kernel trick allows you to compute dot products in a high-dimensional (possibly infinite) feature space without explicitly computing the feature transformation. Any algorithm that can be expressed in terms of dot products (like SVM) can be kernelized. For RBF, the implicit feature space is infinite-dimensional.

**Q2: How do RBF and polynomial kernels differ?**
> RBF (Gaussian) kernel: similarity decays exponentially with distance — it's local. Good for general-purpose use. Polynomial kernel: captures feature interactions up to degree d — it's global. Good when you expect interactions between features.

**Q3: What is the role of γ in the RBF kernel?**
> γ controls the influence radius of each training point. Small γ (e.g., 0.01): wide influence, very smooth decision boundary (high bias, low variance). Large γ (e.g., 10): each point influences only its immediate neighborhood (low bias, high variance — can overfit). The optimal γ is usually found via cross-validation.

**Q4: Why is the dual formulation preferred for kernel SVM?**
> The primal formulation requires explicitly computing the feature mapping φ(x), which can be infinite-dimensional (RBF kernel). The dual formulation only requires kernel evaluations K(x, z) = φ(x)·φ(z), which we can compute directly without constructing φ. This is the essence of the kernel trick.

**Q5: What is the SMO algorithm and why don't we use it here?**
> Sequential Minimal Optimization (SMO) is the standard algorithm for training kernel SVMs. It breaks the quadratic programming problem into small 2-variable subproblems that can be solved analytically. Our implementation uses a simpler gradient-based approach for educational clarity, which is less efficient but easier to understand.

## 12. Further Reading
- Andrew Ng's CS229 — Kernel Methods lecture notes
- "The Elements of Statistical Learning" by Hastie et al. — Chapter 12
- Wikipedia: Kernel method — https://en.wikipedia.org/wiki/Kernel_method
- Scikit-learn SVC documentation — https://scikit-learn.org/stable/modules/svm.html
- "Pattern Recognition and Machine Learning" by Bishop — Chapter 7
