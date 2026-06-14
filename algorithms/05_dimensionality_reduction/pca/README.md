# Principal Component Analysis (PCA)

> **Category:** Dimensionality Reduction — Unsupervised

---

## 1. One-Line Summary
PCA is an unsupervised linear dimensionality reduction technique that projects data onto the directions of maximum variance, capturing the most important structure with fewer dimensions.

## 2. Intuition
Imagine you have a cloud of 3D points shaped like a flat pancake. Most of the information lies on the two long axes of the pancake — the third dimension (thickness) is nearly zero. PCA finds those "long" directions (principal components) and lets you drop the short ones with minimal information loss.

It's like looking at a photo of a 3D scene — you're projecting 3D reality onto a 2D plane from the angle that shows the most detail.

## 3. The Math

**Step 1 — Center the data:**
$$X_{\text{centered}} = X - \bar{X}$$

**Step 2 — Covariance matrix:**
$$C = \frac{1}{n-1} X_{\text{centered}}^T X_{\text{centered}}$$

**Step 3 — Eigenvalue decomposition:**
$$C v_i = \lambda_i v_i$$

**Step 4 — Projection:**
$$X_{\text{reduced}} = X_{\text{centered}} W_k$$

where $W_k$ contains the top $k$ eigenvectors (columns).

| Symbol | Meaning |
|--------|---------|
| X | Data matrix (n_samples × n_features) |
| $\bar{X}$ | Per-feature mean |
| C | Covariance matrix (n_features × n_features) |
| $\lambda_i$ | i-th eigenvalue (variance along component) |
| $v_i$ | i-th eigenvector (principal component) |
| k | Number of components to retain |

## 4. Pseudocode
```
function fit(X):
    1. Compute mean of each feature → mean
    2. Center X: X_c = X - mean
    3. Compute covariance: C = (X_c^T X_c) / (n-1)
    4. Compute eigendecomposition of C
    5. Sort eigenvalues descending → λ[1..m]
    6. Keep top-k eigenvectors → W_k
    7. Store mean, W_k, explained variance ratio

function transform(X_new):
    1. Center: X_c = X_new - mean
    2. Return X_c @ W_k
```

## 5. Assumptions & When to Use
- **Data is centered** (handled internally).
- **Variance captures signal** — PCA assumes high-variance directions are important (not always true for classification).
- **Linear structure** — PCA only finds linear subspaces. Use t-SNE or UMAP for non-linear structure.
- **Features should be scaled** — otherwise features with larger scales dominate. Always standardize before PCA.
- **Best when:** visualization (2D/3D), noise reduction, pre-processing for downstream models.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Fast and deterministic | Only captures linear structure |
| Removes noise by dropping low-variance components | Principal components are hard to interpret |
| Reduces overfitting in downstream models | Sensitive to feature scaling |
| Decorrelates features | Assumes orthogonality of components |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Covariance matrix | O(n m²) | O(m²) |
| Eigendecomposition | O(m³) | O(m²) |
| Transform | O(n m k) | O(n k) |

where n = samples, m = original features, k = components.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_components` | Number of dimensions to keep | Plot explained variance ratio vs. k; choose elbow point. Use 2 for visualization. |

## 9. Implementation Notes
- We use `np.linalg.eigh` (for symmetric matrices) instead of `np.linalg.eig` — it's faster and numerically more stable for covariance matrices.
- Eigenvalues are sorted in descending order; the top-k eigenvectors form the projection matrix.
- The explained variance ratio helps decide how many components to keep: sum until you reach 90–95%.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Input shape: (300, 3)
  Reduced shape: (300, 2)
  Explained variance ratio: [0.7238 0.2385]
  Cumulative: 0.9623
```

## 11. Interview Q&A

**Q1: How does PCA differ from feature selection?**
> PCA creates new features (linear combinations of originals) — this is feature extraction, not selection. The new features are uncorrelated and ordered by variance but have no direct physical meaning.

**Q2: Should you standardize data before PCA?**
> Yes — PCA is not scale-invariant. If features are on different scales (e.g., cm vs. kg), those with larger variance will dominate. Standardize to zero mean and unit variance before applying PCA.

**Q3: How do you choose the number of components?**
> Use the cumulative explained variance ratio. Pick k such that the sum exceeds a threshold (e.g., 0.95). Alternatively, look for an "elbow" in the scree plot of eigenvalues.

**Q4: Is PCA appropriate for classification?**
> Sometimes — but PCA is unsupervised and may discard low-variance directions that are critical for separating classes. LDA is a supervised alternative that maximises class separation instead of variance.

**Q5: What is the relationship between PCA and SVD?**
> PCA on centered data is equivalent to SVD of the centered data matrix. The right singular vectors V are the principal components, and singular values Σ relate to eigenvalues: λᵢ = σᵢ²/(n-1).

## 12. Further Reading
- Andrew Ng's Stanford CS229 Lecture Notes on PCA
- Chapter 8 of "Hands-On Machine Learning" by Aurélien Géron
- Wikipedia: Principal Component Analysis — https://en.wikipedia.org/wiki/Principal_component_analysis
