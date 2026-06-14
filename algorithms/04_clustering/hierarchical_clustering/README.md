# Hierarchical / Agglomerative Clustering

> **Category:** Unsupervised Learning — Clustering

---

## 1. One-Line Summary
Agglomerative Hierarchical Clustering builds a binary tree of clusters by starting with each point as its own cluster and repeatedly merging the two closest clusters until the desired number remains.

## 2. Intuition
Think of organizing a group of people by similarity. Start with everyone in their own group. Find the two most similar people and merge them into a pair. Then find the next most similar pair/group and merge. Continue until you have K large groups.

The result is a hierarchy (dendrogram) showing the entire merging history — like a family tree of data points.

## 3. The Math

**Linkage Criteria:**

| Linkage | Distance between clusters A and B |
|---------|----------------------------------|
| Single  | $\min_{a \in A, b \in B} d(a, b)$ |
| Complete| $\max_{a \in A, b \in B} d(a, b)$ |
| Average | $\frac{1}{ |A| \cdot |B| } \sum_{a \in A} \sum_{b \in B} d(a, b)$ |

**Distance metric:** typically Euclidean: $d(a, b) = \lVert a - b \rVert_2$

## 4. Pseudocode
```
function Agglomerative(X, K, linkage):
    1. Compute pairwise distance matrix D of all n points
    2. Initialize n clusters, each containing one point
    3. While number of clusters > K:
        a. Find closest pair of clusters by linkage criterion
        b. Merge them into one cluster
    4. Return cluster labels
```

## 5. Assumptions & When to Use
- **No assumption on cluster shape** (unlike K-Means).
- **Good for:** small datasets (< 1000 points), when you want a dendrogram, when cluster count is unknown.
- **Bad for:** large datasets (O(n³) naive, O(n² log n) with optimizations).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| No need to specify K (use dendrogram to decide) | O(n³) naive — expensive for large datasets |
| Produces a hierarchy (dendrogram) | Greedy — merges cannot be undone |
| Works with any distance metric | Sensitive to noise/outliers |
| Different linkages reveal different structures | Single linkage can chain (long string-like clusters) |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Naive implementation | O(n³) | O(n²) for distance matrix |
| With priority queue | O(n² log n) | O(n²) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_clusters` | Target number of clusters | Dendrogram cut |
| `linkage` | How cluster distance is measured | Single → thin clusters, Complete → compact, Average → balanced |

## 9. Implementation Notes
- The naive O(n³) implementation recomputes all cluster distances each iteration. Real libraries use priority queues (e.g., scipy's `linkage` function) to achieve O(n² log n).
- The distance matrix is precomputed for efficiency.
- Tie-breaking uses the iteration index (deterministic with given random_state).

## 10. How to Run
```bash
python example.py
```

## 11. Interview Q&A

**Q1: What is the difference between single, complete, and average linkage?**
> Single linkage merges based on the closest pair (tends to chain). Complete uses the farthest pair (tight clusters). Average is a compromise.

**Q2: How do you choose where to cut the dendrogram?**
> Look for large vertical gaps (height differences) in the dendrogram — those indicate natural cluster boundaries.

**Q3: Is hierarchical clustering deterministic?**
> Yes, given the same data and linkage — unlike K-Means which depends on initialization.

**Q4: Why is hierarchical clustering slow for large datasets?**
> The distance matrix is O(n²) and the merging requires O(n³) naive. Scipy's implementation is O(n² log n).

**Q5: What is the curse of dependency in hierarchical clustering?**
> Once two points are merged, they can never be separated. A bad merge early on propagates through the entire hierarchy.

## 12. Further Reading
- Chapter 14 of "The Elements of Statistical Learning" by Hastie et al.
- Wikipedia: Hierarchical clustering — https://en.wikipedia.org/wiki/Hierarchical_clustering
- Scipy's linkage function documentation
