# DBSCAN

> **Category:** Unsupervised Learning — Clustering

---

## 1. One-Line Summary
DBSCAN groups points that are densely packed together (within radius eps, with at least min_samples neighbors), marking points in sparse regions as noise.

## 2. Intuition
Imagine you have a map of cities. DBSCAN says: "if there are at least 5 houses within 1 km of your house, you're in a town (core). If you're within 1 km of a town but don't have enough nearby houses yourself, you're a suburb (border). If you're isolated in the countryside, you're noise."

Unlike K-Means, DBSCAN doesn't force every point into a cluster — noise points get label -1.

## 3. The Math

**Definitions:**
- **ε-neighborhood** of p: $N_ε(p) = \{ q | d(p, q) \leq ε \}$
- **Core point:** $|N_ε(p)| \geq \text{min\_samples}$
- **Border point:** not core, but within ε of a core point
- **Noise point:** neither core nor border

**Density-reachability:** p is directly density-reachable from q if p ∈ N_ε(q) and q is core. Transitive closure of this relation defines clusters.

## 4. Pseudocode
```
function DBSCAN(X, eps, min_samples):
    1. Compute pairwise distance matrix
    2. Label each point as core or not
    3. For each unvisited core point:
        a. Start a new cluster
        b. BFS: visit all density-reachable points
        c. Assign cluster label
    4. All remaining unlabeled points are noise (-1)
```

## 5. Assumptions & When to Use
- **Clusters have similar density** — varying density can be problematic.
- **Good for:** arbitrary cluster shapes, noise detection, no need to specify K.
- **Bad for:** high-dimensional data (curse of density), clusters with very different densities.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Does not require specifying K | Sensitive to eps and min_samples |
| Identifies noise/outliers | Struggles with varying density clusters |
| Works with arbitrary cluster shapes | Poor performance in high dimensions |
| Only two hyperparameters | eps is hard to tune without domain knowledge |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Naive | O(n²) | O(n²) — distance matrix |
| With spatial index (KD-tree) | O(n log n) best | O(n) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `eps` | Radius for neighborhood search | K-distance graph: look for "elbow" |
| `min_samples` | Min points for core density | 2 × dimensionality is a common heuristic |

## 9. Implementation Notes
- The full O(n²) distance matrix is precomputed for simplicity. Production DBSCAN uses KD-trees or ball trees.
- Core points are determined by counting neighbors within eps.
- Cluster expansion uses BFS from each unvisited core point.
- Border points receive a label when visited from a core neighbor but do not expand.

## 10. How to Run
```bash
python example.py
```

## 11. Interview Q&A

**Q1: How is DBSCAN different from K-Means?**
> DBSCAN doesn't require K, handles arbitrary cluster shapes, and can mark points as noise. K-Means forces all points into spherical clusters.

**Q2: How do you choose eps?**
> Plot the distance to the k-th nearest neighbor (k = min_samples) sorted for all points. Look for an "elbow" — that's eps.

**Q3: Can DBSCAN handle clusters of different densities?**
> Poorly. Since eps is global, denser regions may be split and sparser ones merged. OPTICS is an extension that addresses this.

**Q4: What is a core point vs border point vs noise point?**
> Core: ≥ min_samples within eps. Border: < min_samples but within eps of a core. Noise: not within eps of any core point.

**Q5: Why does DBSCAN struggle with high-dimensional data?**
> Distances become similar in high dimensions (curse of dimensionality), making density definitions unreliable.

## 12. Further Reading
- Ester et al. (1996). "A density-based algorithm for discovering clusters in large spatial databases" — original paper
- Wikipedia: DBSCAN — https://en.wikipedia.org/wiki/DBSCAN
- OPTICS (extension for varying density)
