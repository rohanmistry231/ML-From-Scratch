# Decision Tree Regressor (CART)

> **Category:** Supervised Learning — Regression

---

## 1. One-Line Summary
CART regression tree recursively partitions the feature space into regions and predicts the mean target value in each region, using MSE reduction to choose the best splits.

## 2. Intuition
Imagine trying to fit a step function to a scatter plot. A regression tree divides the x-axis into segments and predicts the average y-value in each segment. More splits = more segments = a more detailed (but potentially overfit) approximation.

Instead of drawing a smooth line through points, you draw a staircase. The algorithm picks the boundaries that minimize the variance of y within each step.

## 3. The Math

**MSE at a node:**
$$MSE(t) = \frac{1}{n_t} \sum_{i \in t} (y_i - \bar{y}_t)^2$$

**Total MSE for a split:**
$$\text{Total MSE} = \sum_{i \in \text{left}} (y_i - \bar{y}_{\text{left}})^2 + \sum_{i \in \text{right}} (y_i - \bar{y}_{\text{right}})^2$$

**Prediction at leaf:**
$$\hat{y}_{\text{leaf}} = \frac{1}{n_{\text{leaf}}} \sum_{i \in \text{leaf}} y_i$$

## 4. Pseudocode
```
function fit(X, y):
    1. Call grow_tree(X, y, depth=0)

function grow_tree(X, y, depth):
    1. If depth==max_depth or n<min_samples_split:
        Return leaf with mean(y)
    2. For each feature:
        a. For each midpoint threshold:
            i.   Split data into left/right
            ii.  Compute weighted MSE
            iii. Track best (lowest MSE) split
    3. If no split reduces MSE: return leaf with mean(y)
    4. Create node with best split
    5. Recurse on left and right subsets
    6. Return node

function predict(X):
    1. For each sample: traverse to leaf
    2. Return leaf mean value
```

## 5. Assumptions & When to Use
- **No distributional assumptions** — non-parametric.
- Captures **non-linear relationships** naturally.
- Good when you expect **threshold effects** or **interaction terms**.
- Works well for **exploratory analysis** and understanding feature importance.
- Less accurate than smooth models for truly linear or polynomial relationships.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| No feature scaling needed | Predicts step functions, not smooth curves |
| Captures non-linear patterns | High variance — small changes can alter tree structure |
| Interpretable rules | Greedy splitting may not be globally optimal |
| Handles mixed data types | Often outperformed by ensemble methods |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training (avg) | O(n × m × log n) | O(n × log n) |
| Training (worst) | O(n × m × n) | O(n) |
| Prediction | O(log n) per sample | O(n) |

where n = samples, m = features.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `max_depth` | Maximum tree depth | 3–15; shallow prevents overfitting |
| `min_samples_split` | Min samples to split | 2–20; larger = simpler tree |
| `min_impurity_decrease` | Minimum MSE reduction to allow split | 0.0–0.01 |

## 9. Implementation Notes
- Uses **MSE (variance)** reduction as the splitting criterion.
- Splits are binary (CART style): `feature ≤ threshold` vs `feature > threshold`.
- Thresholds are midpoints between consecutive sorted unique values.
- Leaf nodes store the **mean** of target values in that region.
- The model uses raw sum of squared errors (not divided by n) to make the parent/child comparison consistent.
- The `score()` method returns R² for consistency with scikit-learn's API.
- Like the classifier, no pruning is implemented.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Decision Tree Regressor (CART) — From Scratch

  Test MSE:  ~0.04–0.08
  Test R²:   ~0.85–0.95
  [sklearn] MSE:  ~0.04–0.08
  [sklearn] R²:   ~0.85–0.95
  ✅ Results match sklearn!

  Multi-feature example
  Test MSE:  ~0.1–0.3

  Effect of max_depth on MSE
  depth=1     train_mse=~0.5   test_mse=~0.5
  depth=3     train_mse=~0.1   test_mse=~0.1
  depth=5     train_mse=~0.05  test_mse=~0.06
  depth=10    train_mse=~0.01  test_mse=~0.08
  depth=None  train_mse=~0.00  test_mse=~0.12
```

## 11. Interview Q&A

**Q1: How does a regression tree differ from a classification tree?**
> Classification trees predict a discrete class (majority vote per leaf) and use Gini impurity or entropy. Regression trees predict a continuous value (mean per leaf) and use MSE (variance) as the splitting criterion.

**Q2: Why does the regression tree produce a step function?**
> Each leaf predicts a single value (the mean of training targets in that region). The tree partitions the feature space into axis-aligned rectangular regions, and within each region the prediction is constant. This inherently creates piecewise constant predictions.

**Q3: How can you reduce overfitting in a regression tree?**
> (1) Limit `max_depth`. (2) Increase `min_samples_split`. (3) Use cost-complexity pruning: grow a full tree, then prune back branches that minimally increase MSE. (4) Use ensemble methods like Random Forest or Gradient Boosting.

**Q4: Can a regression tree extrapolate beyond the training data?**
> No — a regression tree can only predict values within the range seen during training. Each leaf predicts the mean of training samples in that leaf. If test data falls outside the training range, it will be assigned to an edge leaf whose prediction is based on the nearest training points.

**Q5: How does CART handle features with many unique values?**
> For each feature, CART sorts the values and evaluates midpoints between consecutive values. For a feature with k unique values, it evaluates k-1 possible splits. This is O(k log k) per feature for sorting, which is acceptable for most datasets.

## 12. Further Reading
- Breiman et al. "Classification and Regression Trees" (1984)
- "The Elements of Statistical Learning" by Hastie et al. — Chapters 9, 15
- Wikipedia: Decision tree learning — https://en.wikipedia.org/wiki/Decision_tree_learning
- Scikit-learn Decision Tree documentation — https://scikit-learn.org/stable/modules/tree.html
- "Hands-On Machine Learning" by Géron — Chapter 6
