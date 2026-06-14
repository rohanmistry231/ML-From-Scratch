# Random Forest

> **Category:** Ensemble Methods

---

## 1. One-Line Summary
Random Forest builds many decision trees on bootstrapped data, randomly subsampling features at each split to decorrelate trees, then aggregates via majority vote (classification) or averaging (regression).

## 2. Intuition
A single decision tree can be noisy — small changes in the training data produce very different trees (high variance). Bagging helps by averaging many trees, but the trees remain correlated because they all consider the same strong features for splitting.

Random Forest introduces *feature randomness*: at each split, each tree can only pick from a random subset of features. This forces trees to be more diverse — some trees learn from weak features others ignore. When you average many such diverse trees, the ensemble is both low-bias and low-variance, often producing state-of-the-art results without much tuning.

## 3. The Math

**For each tree $j = 1, ..., m$:**

1. Draw a bootstrap sample $D_j$ of size $n$ from the training data.
2. Grow a decision tree on $D_j$:
   - At each node, randomly select $k$ features from the total $p$ features.
   - Split on the best feature among those $k$ (using Gini impurity or MSE).
   - Continue until a stopping criterion (max depth, min samples per leaf).

**Typical choices for $k$:**

- Classification: $k = \sqrt{p}$
- Regression: $k = p / 3 \approx \text{floor}(p/3)$

**Aggregation:**

- Classification: $\hat{y} = \text{mode}\{\,T_1(x), ..., T_m(x)\,\}$
- Regression: $\hat{y} = \frac{1}{m} \sum_{j=1}^{m} T_j(x)$

## 4. Pseudocode
```
function fit(X, y):
    1. For j = 1 to n_estimators:
        a. Bootstrap sample D_j from (X, y)
        b. Grow a tree on D_j:
            - At each node, randomly select k features
            - Find best split among the k features
            - Recurse left/right
    2. Store all trees

function predict(X_new):
    predictions = [tree.predict(X_new) for tree in forest]
    Return majority vote (classification) or mean (regression)
```

## 5. Assumptions & When to Use
- Features are informative but may have different strengths (random subspacing handles this).
- Works well out-of-the-box with minimal hyperparameter tuning.
- **Best for:** medium-to-high dimensional tabular data (up to ~100K features). Often the best "off-the-shelf" method before trying deep learning.
- Can handle mixed feature types (continuous, categorical).
- Not ideal for very sparse data or when a single interpretable model is required.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Excellent prediction accuracy with little tuning | Not interpretable (hundreds of trees) |
| Handles high-dimensional data well | Can be slow to predict with many trees |
| Provides feature importance scores | Biased toward categorical features with many levels |
| No need for feature scaling | Large memory footprint for many deep trees |
| Naturally handles missing data (via surrogate splits) | May overfit on noisy datasets if max_depth is too high |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training | O(m × n × log(n) × k) per tree | O(m × tree_size) |
| Prediction | O(m × depth) per sample | O(m × tree_size) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_estimators` | Number of trees | Increase until CV error plateaus (~100–1000) |
| `max_depth` | Maximum tree depth | Higher → more complex. Tune via CV (often 5–20). |
| `min_samples_split` | Minimum samples to split | Prevents overfitting. Increase for noisy data. |
| `max_features` | # features considered per split | `sqrt` for classification, `log2` or a fraction for regression |

## 9. Implementation Notes
- Feature subsampling is done per split, not per tree, producing the full Random Forest algorithm (vs. "Bagging with random subspaces").
- Classification auto-detects from the number of unique `y` values (≤ 10 unique → classification).
- Predictions use majority vote for classes; `predict_proba` returns class probabilities as the fraction of trees predicting each class.
- The decision tree uses Gini impurity for classification and variance reduction for regression.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Random Forest Accuracy: ~0.90-0.98
  [sklearn] Accuracy: ~0.90-0.98
  Random Forest RMSE: ~0.10-0.20
  [sklearn] RMSE: ~0.10-0.20
```

## 11. Interview Q&A

**Q1: Why does Random Forest work better than bagging alone?**
> Bagging already reduces variance by averaging bootstrap-trained trees. Random Forest goes further by also decoupling the trees through feature subsampling at each split, which makes the trees even less correlated. Lower correlation → greater variance reduction when averaging.

**Q2: How does Random Forest compute feature importance?**
> Two main methods: (1) *Gini importance* — sum the total decrease in node impurity (weighted by samples reaching the node) across all trees for each feature. (2) *Permutation importance* — measure the drop in accuracy when shuffling a feature's values.

**Q3: What is out-of-bag (OOB) error?**
> Each tree is trained on ~63% of samples (bootstrapped). The remaining ~37% (OOB samples) can be used as a validation set without needing a separate hold-out. The OOB error is computed by aggregating predictions across trees for which each sample was OOB.

**Q4: Is Random Forest prone to overfitting?**
> Increasing `n_estimators` does *not* cause overfitting — the ensemble's error converges as more trees are added. However, individual trees with unbounded `max_depth` can overfit; controlling `max_depth` or `min_samples_leaf` prevents this.

**Q5: How does the number of randomly selected features ($k$) affect performance?**
> Small $k$ → trees are more random, less correlated → lower variance, but each tree is weaker (higher bias). Large $k$ → trees are more correlated → less variance reduction. The optimal $k$ balances bias-variance and is typically around $\sqrt{p}$ for classification.

## 12. Further Reading
- Breiman, L. (2001). "Random Forests." Machine Learning, 45(1), 5–32.
- Chapter 15 of "The Elements of Statistical Learning" by Hastie et al.
- Chapter 7 of "Hands-On Machine Learning" by Aurélien Géron.
