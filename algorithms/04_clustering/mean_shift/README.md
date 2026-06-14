# Mean Shift Clustering

> **Category:** Unsupervised Learning — Clustering

---

## 1. One-Line Summary
Mean Shift is a non-parametric clustering algorithm that iteratively shifts each data point toward the mode (peak of the density) using a kernel density estimate, converging to cluster centers without requiring the number of clusters.

## 2. Intuition
Imagine each data point is a marble on a landscape. Roll each marble uphill toward the area of highest density (where there are the most marbles). Marbles that end up on the same peak belong to the same cluster.

Mean Shift "shifts" each point to the mean of its neighbors within a bandwidth radius, repeating until convergence. Points converging to the same location form a cluster.

## 3. The Math

**Kernel density estimate (flat / uniform kernel):**

$$\hat{f}(x) = \frac{1}{n \cdot V} \sum_{i=1}^{n} K(x - x_i)$$

where $K(u) = 1$ if $\lVert u \rVert \leq \text{bandwidth}$, else 0.

**Mean shift vector:**

$$m(x) = \frac{\sum_{i: \lVert x - x_i \rVert \leq h} x_i}{\sum_{i: \lVert x - x_i \rVert \leq h} 1} - x$$

**Update rule:** $x^{t+1} = x^t + m(x^t)$

| Symbol | Meaning |
|--------|---------|
| h | Bandwidth (kernel radius) |
| x_i | Data points |
| m(x) | Mean shift vector |

## 4. Pseudocode
```
function MeanShift(X, bandwidth):
    1. For each point:
        a. While not converged:
            i. Find all points within bandwidth
            ii. Compute mean of those points
            iii. Shift point to that mean
    2. Merge points that converged to nearby locations
    3. Assign each original point to its nearest mode
```

## 5. Assumptions & When to Use
- **No assumption** on cluster shape or count.
- **Good for:** when you don't know K, clusters have arbitrary shapes, moderate dataset size.
- **Bad for:** large datasets (slow — each point iterates), high-dimensional data, large bandwidth choices.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| No need to specify K | Computationally expensive — O(T · n²) |
| Robust to outliers | Sensitive to bandwidth choice |
| Works with arbitrary cluster shapes | Hard to scale to large datasets |
| Deterministic with fixed bandwidth | Merging threshold affects results |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Per iteration | O(n² · d) | O(n · d) |
| Total | O(T · n² · d) | O(n · d) |

T = iterations, n = samples, d = features.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `bandwidth` | Radius of kernel window | Median pairwise distance (default) or cross-validation |
| `max_iter` | Max iterations per point | Increase if points not converging |
| `merge_tol` | Threshold for merging modes | Typically bandwidth / 2 |

## 9. Implementation Notes
- If bandwidth is not provided, it is estimated as the median of all pairwise distances.
- Each point is independently shifted to its mode — this is embarrassingly parallel but we implement it sequentially for simplicity.
- Converged modes within merge_tol are merged into one cluster.
- The cluster centers represent density modes — local maxima of the kernel density estimate.

## 10. How to Run
```bash
python example.py
```

## 11. Interview Q&A

**Q1: How does Mean Shift estimate the number of clusters?**
> Automatically — by finding the distinct modes (peaks) of the density estimate. Points converging to the same mode form a cluster.

**Q2: What kernel is typically used with Mean Shift?**
> The flat (uniform) kernel and the Gaussian kernel are most common. We use a flat kernel (points within bandwidth get equal weight).

**Q3: How do you choose the bandwidth?**
> Too small → many clusters. Too large → one big cluster. A common heuristic is to use the median of pairwise distances.

**Q4: Why is Mean Shift slow?**
> Each point iterates to convergence, and each iteration computes distances to all other points. O(T · n²) for n points.

**Q5: What is the difference between Mean Shift and K-Means?**
> K-Means needs K. Mean Shift finds K automatically. K-Means assumes spherical clusters; Mean Shift can find arbitrary shapes.

## 12. Further Reading
- Cheng, Y. (1995). "Mean shift, mode seeking, and clustering"
- Comaniciu & Meer (2002). "Mean shift: A robust approach toward feature space analysis"
- Wikipedia: Mean shift — https://en.wikipedia.org/wiki/Mean_shift
