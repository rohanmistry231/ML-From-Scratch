# Decision Tree Classifier (CART)

> **Category:** Supervised Learning — Classification

---

## 1. One-Line Summary
CART (Classification and Regression Trees) builds a binary tree by recursively splitting data on features to minimize Gini impurity, creating interpretable if-then decision rules.

## 2. Intuition
Think of the game "20 Questions" — you ask yes/no questions to narrow down what something is. A decision tree does the same: at each node, it asks "is feature X ≤ threshold T?" and branches left or right. Each leaf contains a prediction (the majority class).

The algorithm picks the question that best separates the classes at each step — measured by how much it reduces impurity (Gini). The result is a tree you can visualize and interpret.

## 3. The Math

**Gini impurity for a node:**
$$G(t) = 1 - \sum_{k=1}^{K} p_{k|t}^2$$

where p_{k|t} is the proportion of class k samples in node t.

**Gini reduction for a split:**
$$\Delta G = G(\text{parent}) - \left( \frac{n_{\text{left}}}{n} G(\text{left}) + \frac{n_{\text{right}}}{n} G(\text{right}) \right)$$

**Stopping criteria:** max depth, minimum samples to split, or pure node.

## 4. Pseudocode
```
function fit(X, y):
    1. Call grow_tree(X, y, depth=0)

function grow_tree(X, y, depth):
    1. If all same class or depth==max_depth or n<min_samples_split:
        Return leaf with most common class
    2. For each feature:
        a. Sort values, find midpoint thresholds
        b. For each threshold:
            i.   Split data into left/right
            ii.  Compute weighted Gini impurity
            iii. Track best (lowest Gini) split
    3. If no split improves Gini: return leaf
    4. Create node with best split
    5. Recurse on left and right subsets
    6. Return node

function predict(X):
    1. For each sample: traverse tree from root to leaf
    2. Return leaf value
```

## 5. Assumptions & When to Use
- **No assumptions about data distribution** — non-parametric.
- Works well with **non-linear relationships** and feature interactions.
- Handles **mixed feature types** (numeric and categorical).
- Excellent when **interpretability** is important.
- Good for **feature selection** — tree shows which features matter most.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Highly interpretable — visualize the tree | Prone to overfitting (deep trees) |
| No feature scaling needed | High variance — small data changes can create very different trees |
| Handles non-linear boundaries | Greedy splitting may miss optimal structure |
| Works with mixed data types | Can be unstable (ensemble methods fix this) |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training (avg) | O(n × m × log n) | O(n × log n) for tree |
| Training (worst) | O(n × m × n) | O(n) for tree nodes |
| Prediction | O(log n) per sample | O(n) for tree |

where n = samples, m = features.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `max_depth` | Maximum tree depth | 3–15; shallow prevents overfitting |
| `min_samples_split` | Min samples required to split | 2–20; larger = simpler tree |
| `min_impurity_decrease` | Minimum Gini reduction to allow split | 0.0–0.01; higher = fewer splits |

## 9. Implementation Notes
- Uses **Gini impurity** as the splitting criterion (entropy is also common; Gini is slightly faster).
- Splits are binary (CART style), testing `feature ≤ threshold`.
- Thresholds are midpoints between sorted unique feature values.
- The tree is grown **greedily** — picks the best split at each node without lookahead.
- Leaf nodes store a single class prediction (majority vote).
- The `predict_proba` method returns one-hot vectors matching leaf predictions.
- No pruning is implemented (see cost-complexity pruning for production use).

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Decision Tree Classifier (CART) — From Scratch

  Test accuracy:  ~0.85–0.95
  [sklearn] accuracy:  ~0.85–0.95
  ✅ Results match sklearn!

  Effect of max_depth
  depth=1     train_acc=~0.60  test_acc=~0.60
  depth=3     train_acc=~0.80  test_acc=~0.80
  depth=5     train_acc=~0.90  test_acc=~0.88
  depth=10    train_acc=~0.98  test_acc=~0.90
  depth=None  train_acc=~1.00  test_acc=~0.88
```

## 11. Interview Q&A

**Q1: What is the difference between Gini impurity and entropy?**
> Both measure node impurity. Gini = 1 - Σp², ranges [0, 0.5]. Entropy = -Σp·log₂(p), ranges [0, 1]. Gini is slightly faster to compute. In practice, they give nearly identical trees. Gini tends to isolate the most frequent class, while entropy produces slightly more balanced splits.

**Q2: Why are decision trees prone to overfitting?**
> A tree can grow until every leaf contains a single sample (100% training accuracy), memorizing noise. This is why `max_depth`, `min_samples_split`, and pruning are essential. Ensemble methods (Random Forest) fix this by averaging many trees.

**Q3: How does CART handle categorical features?**
> CART naturally handles numeric features. For categorical features with k categories, it considers all 2^(k-1) - 1 possible binary splits — which can be expensive. In practice, one-hot encoding is often used, or the tree uses specialized algorithms (e.g., Hellinger distance for high-cardinality categories).

**Q4: What makes a decision tree interpretable?**
> Each path from root to leaf is a set of if-then rules. You can print the tree, visualize it, or extract rules. This is why decision trees are popular in medicine and finance — domain experts can validate the reasoning.

**Q5: What is the difference between CART and C4.5?**
> CART produces binary splits (always two children). C4.5 can have multi-way splits. CART uses Gini; C4.5 uses entropy (gain ratio). CART handles both classification and regression; C4.5 is classification-only. CART is the basis for Random Forest; C4.5 is the basis for See5/C5.0.

## 12. Further Reading
- Breiman et al. "Classification and Regression Trees" (1984) — the original CART book
- "The Elements of Statistical Learning" by Hastie et al. — Chapters 9, 15
- Wikipedia: Decision tree learning — https://en.wikipedia.org/wiki/Decision_tree_learning
- Scikit-learn Decision Tree documentation — https://scikit-learn.org/stable/modules/tree.html
- "Hands-On Machine Learning" by Géron — Chapter 6
