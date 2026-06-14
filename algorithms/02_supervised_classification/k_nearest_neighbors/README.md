# K-Nearest Neighbors (KNN)

> **Category:** Supervised Learning — Classification / Regression

---

## 1. One-Line Summary
KNN predicts the label of a new sample by majority vote (classification) or averaging (regression) among its k closest training points in feature space.

## 2. Intuition
Birds of a feather flock together. If you want to know the class of a new data point, look at the k training points closest to it in feature space. If 4 out of 5 nearest neighbors are "cat", the new point is probably a "cat" too.

KNN is a **lazy learner** — it does no actual training; it just memorizes the dataset and does all the work at prediction time.

## 3. The Math

**Distance metric (Euclidean):**
$$d(x_i, x_j) = \sqrt{\sum_{k=1}^{m} (x_{ik} - x_{jk})^2}$$

**Classification prediction (majority vote):**
$$\hat{y} = \underset{c}{\arg\max} \sum_{i=1}^{k} \mathbb{1}(y_{(i)} = c)$$

**Regression prediction (mean):**
$$\hat{y} = \frac{1}{k} \sum_{i=1}^{k} y_{(i)}$$

## 4. Pseudocode
```
function fit(X, y):
    1. Store X as X_train, y as y_train

function predict(X_new):
    1. For each sample x in X_new:
        a. Compute distance to every training point
        b. Sort distances, pick k smallest indices
        c. For classification: majority vote of k labels
        d. For regression: mean of k target values
    2. Return predictions
```

## 5. Assumptions & When to Use
- **Features are numeric and scaled** — distances are sensitive to magnitude.
- **Data has meaningful distance structure** — irrelevant features hurt performance.
- Works well with small to medium datasets; poor with very high dimensions (curse of dimensionality).
- Best when decision boundaries are irregular and non-linear.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| No training phase (lazy learner) | Slow prediction — O(n) per sample |
| Naturally handles multi-class | Sensitive to irrelevant features |
| Non-parametric — no shape assumption | Curse of dimensionality in high-D |
| Simple to implement and understand | Needs careful feature scaling |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training | O(1) — just store data | O(n × m) — store all data |
| Prediction (naive) | O(n × m × k) — full scan + sort | O(n) for distances |
| Prediction (optimized) | O(log n × m) with KD-tree/Ball-tree | O(n) for tree |

where n = samples, m = features.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_neighbors` | Number of neighbors to vote | 3–15 typical; use CV to optimize |
| `metric` | Distance function | 'euclidean' for continuous, 'manhattan' for high-D |

## 9. Implementation Notes
- This is a **lazy** learner: `fit()` just memorizes the data; all computation happens in `predict()`.
- We use `utils.distances.euclidean` as the default distance metric.
- For prediction, we brute-force compute all distances — O(n) per query. Real-world KNN uses KD-trees or ball trees for speed.
- Feature scaling (StandardScaler) is critical — without it, features with larger ranges dominate distances.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  K-Nearest Neighbors — From Scratch

  Classification
  Test accuracy:  ~0.85–0.95
  [sklearn] accuracy:  ~0.85–0.95
  ✅ Results match sklearn!

  Regression
  Test MSE:  ~0.01–0.05
  [sklearn] MSE:  ~0.01–0.05
  ✅ Results match sklearn!
```

## 11. Interview Q&A

**Q1: What is the "curse of dimensionality" in KNN?**
> As the number of features grows, all points become approximately equidistant — the nearest neighbor is almost as far as the farthest. This makes distance-based methods ineffective. Rule of thumb: KNN struggles beyond ~20 features.

**Q2: How do you choose k?**
> Small k (e.g., 1) leads to overfitting — noisy decision boundary. Large k smooths the boundary but may underfit. Use cross-validation to find the optimal k, typically between 3 and 15.

**Q3: Why is feature scaling important for KNN?**
> Distance combines all features equally. If one feature ranges from 0–1 and another from 0–1000, the second feature dominates the distance, making the first effectively irrelevant. Standardization fixes this.

**Q4: How can KNN be made faster for large datasets?**
> Use KD-trees (for low-D) or Ball-trees (for high-D) to store training data, reducing query time from O(n) to O(log n). Approximate nearest neighbor methods (e.g., locality-sensitive hashing) trade accuracy for speed.

**Q5: What is the difference between a lazy and an eager learner?**
> Lazy learners (KNN) do no work at training time but do extensive work at prediction time. Eager learners (e.g., logistic regression, decision trees) build a model during training, making prediction fast. Lazy learners are good when the training set changes frequently.

## 12. Further Reading
- "The Elements of Statistical Learning" by Hastie et al. — Chapter 13
- Wikipedia: K-nearest neighbors algorithm — https://en.wikipedia.org/wiki/K-nearest_neighbors_algorithm
- Scikit-learn KNN user guide — https://scikit-learn.org/stable/modules/neighbors.html
- "Hands-On Machine Learning" by Géron — Chapter 5
