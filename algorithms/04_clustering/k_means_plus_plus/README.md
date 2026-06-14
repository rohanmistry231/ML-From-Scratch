# K-Means++ Clustering

> **Category:** Unsupervised Learning — Clustering

---

## 1. One-Line Summary
K-Means++ improves K-Means by spreading out initial centroids: the first is chosen uniformly, and each subsequent centroid is selected with probability proportional to its squared distance from the nearest existing centroid.

## 2. Intuition
Standard K-Means initializes centroids randomly, which can lead to poor clustering (local minima). K-Means++ fixes this by choosing centroids that are far apart from each other — like placing flags on a map so they cover different regions rather than clumping together.

This simple change drastically improves solution quality and convergence speed.

## 3. The Math

**Initialization procedure:**

1. Choose $\mu_1$ uniformly from $X$.
2. For each point $x_i$, compute $D(x_i) = \min_{j < k} \lVert x_i - \mu_j \rVert^2$.
3. Choose $\mu_k$ from $X$ with probability $P(x_i) = \frac{D(x_i)^2}{\sum_{j} D(x_j)^2}$.
4. Repeat steps 2–3 until K centroids are chosen.

**After initialization: same Lloyd algorithm as K-Means.**

## 4. Pseudocode
```
function KMeansPlusPlus(X, K):
    1. Pick first centroid randomly from X
    2. For k = 2 to K:
        a. For each point, compute D(x) = min distance to existing centroids
        b. Pick next centroid with prob ∝ D(x)²
    3. Run standard K-Means with these centroids
```

## 5. Assumptions & When to Use
- Same as K-Means: spherical clusters, roughly equal sizes.
- **Always prefer K-Means++ over random initialization** — it is standard practice (scikit-learn's default).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Much better initialization than random | Slightly more expensive init (O(Kn) extra) |
| Theoretical guarantee: O(log K) approximation to optimal inertia | Still assumes spherical clusters |
| Simple to implement | Still requires K as input |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Initialization | O(n · K · d) — pairwise distance calcs | O(n · d) |
| Lloyd loop | O(n · K · d · I) | O(K · d) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_clusters` | Number of clusters K | Elbow / silhouette |
| `max_iter` | Max iterations | Increase if needed |
| `tol` | Convergence threshold | Smaller = more precise |

## 9. Implementation Notes
- The probability weight for each point is $D(x)^2$, ensuring far-away points are more likely to be chosen as new centroids.
- This is the standard initialization used by scikit-learn's KMeans with `init="k-means++"` (the default).

## 10. How to Run
```bash
python example.py
```

## 11. Interview Q&A

**Q1: Why does K-Means++ work better than random initialization?**
> Spreparing centroids reduces the chance of poor local minima. The probabilistic spread ensures diverse coverage of the data space.

**Q2: What theoretical guarantee does K-Means++ provide?**
> It achieves an O(log K)-approximation to the optimal K-Means objective in expectation.

**Q3: Is K-Means++ slower than K-Means?**
> Slightly — initialization requires distance computations. But the Lloyd loop converges faster, often making total time shorter.

**Q4: Does scikit-learn use K-Means++ by default?**
> Yes. `sklearn.cluster.KMeans` default init is `"k-means++"`.

**Q5: Can K-Means++ initialization fail?**
> It still has randomness, so results vary. But variance is much lower than random init. Multiple restarts further improve robustness.

## 12. Further Reading
- Arthur & Vassilvitskii (2007). "k-means++: The advantages of careful seeding" — original paper
- Wikipedia: k-means++ — https://en.wikipedia.org/wiki/K-means%2B%2B
