# Bagging (Bootstrap Aggregating)

> **Category:** Ensemble Methods

---

## 1. One-Line Summary
Bagging reduces variance by training multiple models on bootstrap samples of the data and aggregating their predictions via voting (classification) or averaging (regression).

## 2. Intuition
Imagine you have a single "expert" who makes mistakes because they overthink small details of the data. Instead of relying on that one expert, you create many slightly different versions of the expert by showing each a random subset of the data (with replacement). Each expert sees different examples, so their mistakes are different. When you put them all in a room and let them vote, the majority opinion is typically much more reliable than any individual.

## 3. The Math

**Bootstrap sample:** Given dataset $D = \{(x_1, y_1), ..., (x_n, y_n)\}$, create $m$ training sets $D_1, ..., D_m$, each of size $n$, by sampling uniformly *with replacement* from $D$.

**Base learners:** Train a model $h_j(x)$ on each $D_j$.

**Aggregation:**

- **Classification (majority vote):** $\hat{y} = \text{mode}\{h_1(x), h_2(x), ..., h_m(x)\}$
- **Regression (averaging):** $\hat{y} = \frac{1}{m} \sum_{j=1}^{m} h_j(x)$

**Why it works:** If each base learner has variance $\sigma^2$, the ensemble average has variance $\sigma^2 / m$ (assuming uncorrelated errors). In practice, bootstrap sampling creates diversity that reduces both variance and, surprisingly, often doesn't increase bias much.

## 4. Pseudocode
```
function fit(X, y):
    1. For j = 1 to n_estimators:
        a. Draw bootstrap sample D_j from (X, y) with replacement
        b. Train base estimator h_j on D_j
    2. Store all h_j

function predict(X_new):
    1. Get predictions from all h_j on X_new
    2. If classification: return majority vote
    3. If regression: return mean prediction
```

## 5. Assumptions & When to Use
- Works well with high-variance, low-bias base estimators (e.g., deep decision trees).
- Bootstrap samples should be large enough to capture the data distribution (default 100% of training size).
- **Best for:** reducing overfitting in complex models. Less helpful if the base model is already low-variance (e.g., linear regression).
- Not ideal when you need a single interpretable model.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Reduces variance without increasing bias much | Loses interpretability (hundreds of trees) |
| Easy to parallelise (each tree is independent) | Slower prediction than single model |
| Handles both classification and regression | May not help much with stable, low-variance models |
| Robust to outliers (averaging smooths extreme predictions) | Requires storing all base models in memory |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training | O(m × t) where m = n_estimators, t = single tree training time | O(m × tree_size) |
| Prediction | O(m × depth) per sample | O(m × tree_size) for stored models |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_estimators` | Number of base models | Increase until validation error plateaus. Typical range: 10–500. |
| `max_samples` | Fraction of data per bootstrap sample | 0.5–1.0. Smaller values increase diversity but may increase bias. |
| `max_depth` | Depth of each decision tree | Trade-off between bias (shallow) and variance (deep). Tune via CV. |

## 9. Implementation Notes
- A `DecisionTree` base estimator is implemented within the module — no external ML libraries used.
- The algorithm auto-detects classification vs. regression by checking the number of unique values in `y`.
- Bootstrap sampling uses `np.random.choice` with `replace=True`. Each tree sees about 63.2% of unique samples on average (the rest are out-of-bag).
- Aggregation uses `Counter.most_common(1)` for majority vote and `np.mean` for averaging.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Bagging Accuracy: ~0.90-0.95
  [sklearn] Accuracy: ~0.90-0.95
  Bagging RMSE: ~0.10-0.20
  [sklearn] RMSE: ~0.10-0.20
```

## 11. Interview Q&A

**Q1: What is the key insight behind bagging?**
> Training models on bootstrap replicates decorrelates their errors. Since averaging reduces variance by a factor proportional to the number of models, combining diverse models yields a much more stable predictor.

**Q2: How does bagging differ from boosting?**
> Bagging trains models independently in parallel on bootstrap samples (reducing variance). Boosting trains models sequentially, each focusing on the mistakes of the previous (reducing bias). Bagging is easily parallelisable; boosting is not.

**Q3: What percentage of original samples appear in each bootstrap sample?**
> About 63.2%. The probability a given sample is *not* picked in n draws with replacement is (1 − 1/n)ⁿ ≈ 1/e ≈ 0.368. The unused 36.8% are called out-of-bag (OOB) samples and can be used for validation without a hold-out set.

**Q4: When would bagging not help?**
> When the base estimator is already low-variance (e.g., linear regression, KNN with large K). Bagging works best for high-variance, low-bias models like deep decision trees.

**Q5: What is the difference between bagging and pasting?**
> Bagging samples with replacement; pasting samples without replacement (using disjoint subsets). Pasting is useful when data is too large to hold in memory — each model trains on a distinct chunk.

## 12. Further Reading
- Breiman, L. (1996). "Bagging Predictors." Machine Learning, 24(2), 123–140.
- Chapter 7 of "The Elements of Statistical Learning" by Hastie, Tibshirani, Friedman.
- Chapter 7 of "Hands-On Machine Learning" by Aurélien Géron.
