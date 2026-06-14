# K-Means Clustering

> **Category:** Unsupervised Learning — Clustering

---

## 1. One-Line Summary
K-Means partitions data into K clusters by iteratively assigning points to the nearest centroid and recomputing centroids as the mean of assigned points, minimizing within-cluster variance (inertia).

## 2. Intuition
Imagine you have a scatter plot of customers based on income and spending score. You want to group them into K segments. K-Means is like placing K flags on the map, then every customer walks to the nearest flag. Once everyone is grouped, each flag moves to the center of its group. Repeat until the flags stop moving.

The result is a set of K compact, spherical clusters.

## 3. The Math

**Objective (Inertia / Within-Cluster SSE):**

$$J = \sum_{i=1}^{n} \sum_{k=1}^{K} r_{ik} \lVert x_i - \mu_k \rVert^2$$

Where $r_{ik} = 1$ if point $i$ belongs to cluster $k$, else 0.

**Algorithm (Lloyd's):**

1. **Assignment step:** $r_{ik} = 1$ if $k = \arg\min_j \lVert x_i - \mu_j \rVert^2$
2. **Update step:** $\mu_k = \frac{1}{n_k} \sum_{i: r_{ik}=1} x_i$

| Symbol | Meaning |
|--------|---------|
| K | Number of clusters |
| n | Number of samples |
| x_i | i-th data point |
| μ_k | Centroid of cluster k |
| r_{ik} | Indicator: point i assigned to cluster k |

## 4. Pseudocode
```
function KMeans(X, K):
    1. Randomly pick K points as initial centroids
    2. Repeat until convergence:
        a. For each point, find nearest centroid → assign label
        b. For each cluster, recompute centroid as mean of its points
        c. If centroids moved < tol, stop
    3. Return labels and centroids
```

## 5. Assumptions & When to Use
- **Clusters are spherical** (isotropic) and roughly equal in size.
- **Good for:** large datasets, well-separated clusters, quick prototyping.
- **Bad for:** arbitrary-shaped clusters, clusters of very different sizes/densities, high-dimensional data (curse of dimensionality).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Simple and fast — O(nKd) per iteration | Sensitive to initial centroid choice |
| Scales to large datasets | Assumes spherical clusters |
| Easy to interpret | Must choose K beforehand |
| Guaranteed to converge | Sensitive to outliers |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Per iteration | O(n · K · d) | O(n · d) for data |
| Total | O(n · K · d · I) | O(K · d) for centroids |

n = samples, K = clusters, d = features, I = iterations.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_clusters` | Number of clusters K | Elbow method, silhouette score |
| `max_iter` | Max iterations | Increase if slow convergence |
| `tol` | Convergence threshold | Smaller → more precise, slower |

## 9. Implementation Notes
- Centroids are initialized by randomly sampling K points from the dataset.
- The assignment step uses a vectorized distance computation via the formula $\lVert a-b \rVert^2 = a^2 + b^2 - 2ab$ to avoid explicit loops.
- Empty clusters retain their previous centroid rather than collapsing.
- Inertia decreases monotonically; the algorithm converges to a local minimum.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Number of clusters: 3
  Converged in XX iterations
  Inertia (SSE):      XXXX.XX
  [from-scratch]  ARI: X.XXXX
  [sklearn]       ARI: X.XXXX
  ✅ Inertia matches sklearn!
```

## 11. Interview Q&A

**Q1: How do you choose the right number of clusters K?**
> Use the elbow method (plot inertia vs. K and look for a bend), silhouette score, gap statistic, or domain knowledge.

**Q2: Is K-Means guaranteed to find the global optimum?**
> No. It finds a local minimum. Multiple random restarts or K-Means++ initialization help find a better solution.

**Q3: What happens if a cluster loses all its points during assignment?**
> The centroid stays in place or can be re-initialized. Our implementation keeps it unchanged.

**Q4: How does K-Means handle outliers?**
> Poorly. Outliers can pull centroids away from true clusters. Preprocessing (clipping, DBSCAN for noise detection) helps.

**Q5: Why does K-Means use Euclidean distance? Can we use other metrics?**
> Euclidean distance corresponds to the spherical cluster assumption. Using Manhattan distance gives K-Medoids, which is more robust to outliers.

## 12. Further Reading
- Lloyd, S. (1982). "Least squares quantization in PCM" — original algorithm
- Wikipedia: K-means clustering — https://en.wikipedia.org/wiki/K-means_clustering
- Chapter 9 of "The Elements of Statistical Learning" by Hastie et al.
