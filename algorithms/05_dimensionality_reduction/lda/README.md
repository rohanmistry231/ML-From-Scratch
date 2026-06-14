# Linear Discriminant Analysis (LDA) for Dimensionality Reduction

> **Category:** Dimensionality Reduction — Supervised

---

## 1. One-Line Summary
LDA is a supervised linear dimensionality reduction technique that projects data to a lower-dimensional space by maximising the separation between known classes while minimising the spread within each class.

## 2. Intuition
Imagine you have points from two classes (red and blue) in 2D. If you project onto the x-axis, both classes overlap heavily. If you project onto the y-axis, they also overlap. But there is some diagonal direction where the reds cluster tightly on the left and blues cluster tightly on the right — that's the direction LDA finds.

LDA is like being asked "draw a line on the floor such that two groups of people are as far apart as possible, while each group stays as compact as possible." It uses class labels to guide the projection — unlike PCA which ignores labels entirely.

## 3. The Math

**Within-class scatter matrix:**
$$S_W = \sum_{c=1}^{C} \sum_{i: y_i = c} (x_i - \mu_c)(x_i - \mu_c)^T$$

**Between-class scatter matrix:**
$$S_B = \sum_{c=1}^{C} n_c (\mu_c - \mu)(\mu_c - \mu)^T$$

**Objective — Maximise the Rayleigh quotient:**
$$W^* = \arg\max_W \frac{|W^T S_B W|}{|W^T S_W W|}$$

**Solution — Generalised eigenvalue problem:**
$$S_W^{-1} S_B w_i = \lambda_i w_i$$

| Symbol | Meaning |
|--------|---------|
| X | Data matrix (n_samples × n_features) |
| y | Labels (n_samples,) |
| C | Number of classes |
| $\mu_c$ | Mean of class c |
| $\mu$ | Global mean |
| $n_c$ | Number of samples in class c |
| $S_W$ | Within-class scatter (n_features × n_features) |
| $S_B$ | Between-class scatter (n_features × n_features) |

## 4. Pseudocode
```
function fit(X, y):
    1. Compute global mean → μ
    2. For each class c:
        a. Get samples X_c
        b. Compute class mean → μ_c
        c. Accumulate S_W += (X_c - μ_c)^T (X_c - μ_c)
        d. Accumulate S_B += n_c · (μ_c - μ)(μ_c - μ)^T
    3. Solve S_W^{-1} S_B w = λ w
    4. Sort eigenvalues descending
    5. Keep top-k eigenvectors → W_k

function transform(X_new):
    1. Return X_new @ W_k
```

## 5. Assumptions & When to Use
- **Classes are roughly Gaussian** with shared covariance — LDA assumes each class has the same covariance matrix.
- **Linear separability** — LDA finds a linear projection; if classes are non-linearly separated, LDA will underperform.
- **Number of components is at most C-1** — with C classes, the rank of S_B is C-1, so you can project to at most C-1 dimensions.
- **Best when:** you have labelled data and want to reduce dimensions while preserving class separability. Also works as a classifier (predict the closest class mean in projected space).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Maximises class separation explicitly | Assumes equal covariance across classes |
| Supervised — uses labels to guide projection | Limited to C-1 dimensions |
| Also works as a classifier | Sensitive to outliers (affects scatter matrices) |
| Simple, closed-form solution | Degrades if classes are not linearly separable |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Scatter matrices | O(n m²) | O(m²) |
| Eigendecomposition | O(m³) | O(m²) |
| Transform | O(n m k) | O(n k) |

where n = samples, m = features, k = components, C = classes.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_components` | Number of projection dimensions | Max is C-1. Use k = C-1 for full separation, or smaller for aggressive reduction. |

## 9. Implementation Notes
- We use `np.linalg.pinv` (pseudoinverse) instead of `np.linalg.inv` for numerical stability when S_W might be singular.
- The generalised eigenvalue problem is solved as `pinv(S_W) @ S_B`, then a standard eigenvalue decomposition.
- Only the top k eigenvectors are kept; eigenvalues may be complex due to numerical issues, so we take real parts.
- The explained variance ratio is computed from the eigenvalues of S_W^{-1} S_B, representing the amount of between-class scatter captured.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Input shape: (300, 2)
  Projected shape: (300, 2)
  Mean class separation in projection: ~6.0
```

## 11. Interview Q&A

**Q1: How is LDA different from PCA?**
> PCA is unsupervised — it finds directions of maximum variance ignoring labels. LDA is supervised — it finds directions that maximise class separation. PCA is better for reconstruction; LDA is better for classification tasks.

**Q2: Why can LDA produce at most C-1 components?**
> The between-class scatter matrix S_B is the sum of C rank-1 matrices (each from a class mean vs. global mean), but these have only C-1 degrees of freedom because the class means sum to the global mean. Thus rank(S_B) ≤ C-1, and there are at most C-1 non-zero eigenvalues.

**Q3: What happens if S_W is singular?**
> If there are fewer samples than features, S_W becomes singular (non-invertible). The pseudoinverse handles this gracefully, but the projection may be unstable. Regularised LDA adds a small λI to S_W to fix this.

**Q4: Is LDA a generative or discriminative model?**
> LDA is a generative model — it models the class-conditional distributions as Gaussians with a shared covariance. The projection arises from the parameters of these Gaussians.

**Q5: Can LDA be used for multi-class classification?**
> Yes — after projecting to C-1 dimensions, you can classify a new point by measuring its Mahalanobis distance to each class mean in the projected space and picking the closest class.

## 12. Further Reading
- Chapter 4 of "The Elements of Statistical Learning" by Hastie et al.
- Wikipedia: Linear Discriminant Analysis — https://en.wikipedia.org/wiki/Linear_discriminant_analysis
- Andrew Ng's CS229 Lecture Notes on Generative Learning Algorithms
