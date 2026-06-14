# Singular Value Decomposition (SVD) for Dimensionality Reduction

> **Category:** Dimensionality Reduction — Unsupervised

---

## 1. One-Line Summary
Truncated SVD factorises a matrix X into U Σ V^T and uses the top-k right singular vectors to project data into a lower-dimensional space, providing a numerically stable alternative to PCA.

## 2. Intuition
Think of SVD as a way to "factor" your data matrix into three pieces — a rotation (U), a scaling (Σ), and another rotation (V^T). The singular values Σ tell you how important each direction is. By keeping only the largest singular values (and their corresponding vectors), you get a low-rank approximation of your original data.

It's like compressing an image: you keep the most important color patterns (large singular values) and discard the subtle noise (small singular values). The reconstructed image looks nearly identical but uses much less information.

## 3. The Math

**Full SVD:**
$$X = U \Sigma V^T$$

**Truncated SVD (for dimensionality reduction):**
$$X_k = U_k \Sigma_k V_k^T$$

**Projection:**
$$X_{\text{reduced}} = X V_k$$

| Symbol | Meaning |
|--------|---------|
| X | Data matrix (n_samples × n_features) |
| U | Left singular vectors (n_samples × n_samples) |
| Σ | Diagonal matrix of singular values (descending) |
| V^T | Right singular vectors (n_features × n_features) |
| k | Number of components to retain (k < rank(X)) |

## 4. Pseudocode
```
function fit(X):
    1. Compute SVD: U, Σ, V^T = np.linalg.svd(X)
    2. Keep top-k singular values → Σ_k
    3. Keep top-k right singular vectors → V_k^T
    4. Store U_k, Σ_k, V_k^T

function transform(X_new):
    1. Return X_new @ V_k^T   (project onto top right vectors)
```

## 5. Assumptions & When to Use
- **Data can be any rectangular matrix** — SVD works on any real matrix, no square or positive-definite requirement.
- **Best when:** you want dimensionality reduction without centering (PCA requires centering), or for sparse matrices (e.g., text data / TF-IDF matrices).
- **Feature scaling matters** — like PCA, unscaled features can dominate.
- **Also used for:** matrix completion, recommendation systems (collaborative filtering), image compression.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Works on any matrix (not just square) | Less interpretable than PCA |
| Numerically stable — no covariance matrix needed | Truncated SVD requires computing full SVD first (expensive) |
| Can handle sparse matrices efficiently | Cannot use mean-centering with sparse matrices without destroying sparsity |
| Direct relationship to PCA (on centered data) | |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Full SVD (fit) | O(min(n m², m n²)) | O(n m) |
| Project (transform) | O(n m k) | O(n k) |

where n = samples, m = features, k = components.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_components` | Number of singular values/vectors to retain | Same as PCA — use explained variance ratio elbow plot. |

## 9. Implementation Notes
- We use `np.linalg.svd` with `full_matrices=False` to get the "thin" SVD, which is more memory-efficient when n < m.
- The transform is simply `X @ V_k`, where V_k = Vt[:n_components].T.
- Unlike PCA, SVD does NOT center the data by default — this makes it suitable for sparse matrices where centering would destroy sparsity.
- Explained variance is computed from squared singular values (which equal eigenvalues of X^T X).

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Input shape: (200, 10)
  Reduced shape: (200, 3)
  Top-3 singular values: [9.9531 7.9873 5.9856]
  Explained variance ratio: [0.6235 0.4016 0.2255]
  Cumulative: 0.9343
```

## 11. Interview Q&A

**Q1: How is SVD different from PCA?**
> PCA centres the data and computes the covariance matrix's eigendecomposition. SVD works directly on the data matrix without centering. For centred data, PCA and SVD produce equivalent projections (up to sign). SVD is numerically more stable because it avoids forming the covariance matrix.

**Q2: What is a low-rank approximation and why is it useful?**
> A low-rank approximation X_k = U_k Σ_k V_k^T approximates X using only k singular values. It's the best rank-k approximation to X in the Frobenius norm (Eckart-Young theorem). It's useful for compression, denoising, and latent factor discovery.

**Q3: Can SVD be used on sparse matrices?**
> Yes — truncated SVD is the core of Latent Semantic Analysis (LSA) in NLP. Libraries like scikit-learn's `TruncatedSVD` use iterative methods (power iteration / ARPACK) to avoid computing the full SVD.

**Q4: What do the U, Σ, and V matrices represent?**
> U contains the left singular vectors — row-space structure (which samples are related). Σ contains singular values — importance of each direction. V^T contains right singular vectors — column-space structure (which features combine together).

**Q5: Why use SVD instead of eigen decomposition for PCA?**
> SVD is more numerically stable because it avoids computing X^T X, which can square the condition number and amplify numerical errors. For large matrices, SVD-based PCA is preferred.

## 12. Further Reading
- Chapter 5 of "The Elements of Statistical Learning" by Hastie et al.
- Wikipedia: Singular Value Decomposition — https://en.wikipedia.org/wiki/Singular_value_decomposition
- Eckart-Young theorem — https://en.wikipedia.org/wiki/Low-rank_approximation
