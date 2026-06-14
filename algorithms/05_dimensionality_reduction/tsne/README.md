# t-Distributed Stochastic Neighbor Embedding (t-SNE)

> **Category:** Dimensionality Reduction — Unsupervised, Non-linear

---

## 1. One-Line Summary
t-SNE is a non-linear dimensionality reduction technique that maps high-dimensional data to a low-dimensional space (usually 2D/3D) by preserving pairwise similarities — nearby points stay nearby, faraway points stay faraway.

## 2. Intuition
Imagine you have a high-dimensional "swarm" of points and you want to draw them on a 2D piece of paper. If you just project (like PCA), you might crush clusters together and lose structure. t-SNE instead thinks of each point as having "friends" — points it's close to get high similarity, distant points get near-zero similarity.

It then arranges points in 2D so that the friendship patterns match as closely as possible. If two points were close in high-D, they should be close in 2D; if they were far apart, they should be far apart in 2D. It uses a heavy-tailed t-distribution in the low-D space to avoid the "crowding problem" (where moderate distances all get crushed together).

## 3. The Math

**Step 1 — Pairwise affinities in high-D (Gaussian kernel):**
$$p_{j|i} = \frac{\exp(-\|x_i - x_j\|^2 / 2\sigma_i^2)}{\sum_{k \neq i} \exp(-\|x_i - x_k\|^2 / 2\sigma_i^2)}$$

**Step 2 — Symmetric joint probabilities:**
$$p_{ij} = \frac{p_{j|i} + p_{i|j}}{2n}$$

**Step 3 — Pairwise affinities in low-D (t-Student with 1 df):**
$$q_{ij} = \frac{(1 + \|y_i - y_j\|^2)^{-1}}{\sum_{k \neq l} (1 + \|y_k - y_l\|^2)^{-1}}$$

**Step 4 — KL divergence objective:**
$$C = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$$

**Step 5 — Gradient:**
$$\frac{\partial C}{\partial y_i} = 4 \sum_j (p_{ij} - q_{ij})(y_i - y_j)(1 + \|y_i - y_j\|^2)^{-1}$$

| Symbol | Meaning |
|--------|---------|
| $x_i$ | High-dimensional data point |
| $y_i$ | Low-dimensional embedding of point i |
| $\sigma_i$ | Gaussian bandwidth for point i (set via perplexity) |
| $p_{ij}$ | Pairwise similarity in high-D |
| $q_{ij}$ | Pairwise similarity in low-D |
| n | Number of data points |

## 4. Pseudocode
```
function fit(X):
    1. Compute pairwise squared distances D
    2. For each point i:
        a. Binary search σ_i to achieve target perplexity
        b. Compute conditional probabilities p_{j|i}
    3. Symmetrize: P = (P + P^T) / (2n)
    4. Initialize Y ~ N(0, 1e-4)  (low-D embedding)
    5. For iteration = 1..n_iter:
        a. Compute pairwise distances in embedding
        b. Compute q_{ij} using t-Student kernel
        c. Compute gradient of KL(P || Q)
        d. Update Y with momentum / adaptive learning rate
        e. Center Y (subtract mean)
    6. Store embedding

function transform(X_new):
    Not supported — t-SNE does not learn a parametric mapping.
```

## 5. Assumptions & When to Use
- **Data lies on a low-dimensional manifold** — t-SNE assumes the high-D data can be faithfully embedded in 2D/3D.
- **Perplexity choice matters** — typical values: 5–50. Lower = more local structure, higher = more global structure.
- **Best when:** visualising high-dimensional data (clusters, manifolds), exploratory data analysis.
- **Not for:** feature extraction for downstream models (t-SNE is non-parametric — no transform for new points), or preserving global structure at scale.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Excellent at revealing clusters | Non-deterministic (different runs give different results) |
| Preserves local structure well | Does NOT preserve global structure well |
| Handles non-linear manifolds | Slow — O(n²) per iteration |
| No parametric form = flexible | Cannot embed new data points |
| | Perplexity hyperparameter is sensitive |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Pairwise distances | O(n² m) | O(n²) |
| Per iteration (gradient) | O(n² d) | O(n²) |
| Total | O(n² m + T n² d) | O(n²) |

where n = samples, m = original dims, d = embedding dims, T = iterations.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_components` | Embedding dimension | Usually 2 (visualization). 3 for interactive plots. |
| `perplexity` | Effective number of neighbours | Try 5, 10, 30, 50. Larger = more global view. |
| `learning_rate` | Gradient step size | Usually 100–1000. Too low = poor convergence, too high = distortions. |
| `n_iter` | Number of optimisation steps | 500–1000 for small data, up to 5000 for larger. |

## 9. Implementation Notes
- Perplexity is matched via binary search over σ for each point individually — this ensures each point has a well-calibrated neighbourhood size.
- The low-D kernel uses a Cauchy distribution (t-Student with 1 degree of freedom) which has heavier tails than a Gaussian — this avoids the crowding problem by allowing moderate distances in high-D to map to larger distances in low-D.
- Early exaggeration (multiplying P by a constant for the first ~250 iterations) speeds up cluster formation but is omitted here for simplicity.
- This is a O(n²) algorithm — for real-world use, consider Barnes-Hut approximation or FIt-SNE for large datasets.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Data shape: (150, 3)
  Running t-SNE (may take a few seconds)...
  Embedded shape: (150, 2)
  Intra/inter distance ratio: ~0.45
```

## 11. Interview Q&A

**Q1: Why does t-SNE use a t-distribution in low-D instead of a Gaussian?**
> The t-distribution has heavier tails, which solves the "crowding problem" — moderate distances in high-D map to larger distances in low-D, preventing points from piling up in the centre of the embedding. This is known as "repulsion" between dissimilar points.

**Q2: Why is t-SNE non-deterministic?**
> t-SNE initialises the embedding randomly and uses stochastic optimisation (SGD-like). Different random seeds produce different embeddings, though the cluster structure should be broadly consistent at the same perplexity.

**Q3: Can t-SNE be used to embed new test points?**
> No — t-SNE learns a non-parametric mapping (just the positions of training points). To embed new points, you'd need to re-run t-SNE on the full dataset. Parametric t-SNE or UMAP are alternatives for this.

**Q4: What does perplexity mean intuitively?**
> Perplexity is a smooth measure of the effective number of neighbours. Perplexity 30 means each point considers ~30 neighbours as "close." Lower perplexity focuses on very local structure; higher perplexity considers more global structure.

**Q5: How does t-SNE compare to UMAP?**
> UMAP (Uniform Manifold Approximation) is a newer method that is faster, better preserves global structure, and has a more principled theoretical foundation. t-SNE remains popular for its simplicity and widespread adoption.

## 12. Further Reading
- Original paper: L.J.P. van der Maaten & G.E. Hinton, "Visualizing Data using t-SNE" (2008)
- How to Use t-SNE Effectively — distill.pub/2016/misread-tsne
- Wikipedia: t-Distributed Stochastic Neighbor Embedding — https://en.wikipedia.org/wiki/T-distributed_stochastic_neighbor_embedding
