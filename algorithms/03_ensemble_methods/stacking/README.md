# Stacking (Stacked Generalization)

> **Category:** Ensemble Methods

---

## 1. One-Line Summary
Stacking combines multiple base models by training a meta-model on their predictions (as features), learning how to best blend them.

## 2. Intuition
Imagine you're trying to predict housing prices. You ask three experts: a linear regression specialist, a decision tree expert, and a neural network whiz. Each gives you a price estimate. Rather than simple averaging, you hire a "meta-expert" who studies the three estimates and learns a pattern: "When the linear model says $300K, the tree model says $280K, and the net says $310K, the true price is usually around $305K."

The meta-model learns the strengths and weaknesses of each base model, producing a weighted combination that is more accurate than any individual model.

## 3. The Math

**Level-0 (Base models):** Train $M$ different models $h_1, h_2, ..., h_M$ on the training data.

**Level-1 (Meta features):** For each sample $x_i$, construct a new feature vector:
$$z_i = (h_1(x_i), h_2(x_i), ..., h_M(x_i))$$

**To avoid overfitting,** use $K$-fold cross-validation:

1. Split data into $K$ folds.
2. For each fold $k$:
   - Train $h_j$ on the other $K-1$ folds.
   - Predict fold $k$ to get out-of-fold predictions.
3. Stack all out-of-fold predictions as meta-features $Z$.

**Level-1 (Meta-model):** Train meta-model $g$ on $(z_i, y_i)$.

**Final prediction:**
$$\hat{y} = g(h_1(x), h_2(x), ..., h_M(x))$$

where the $h_j$ are retrained on the full dataset.

## 4. Pseudocode
```
function fit(X, y):
    # Out-of-fold meta-features
    For fold k in K folds:
        X_train, y_train = all folds except k
        For each base model h_j:
            h_j.fit(X_train, y_train)
            fold_predictions[k] = h_j.predict(X_k)
    Z = stack all fold_predictions (n_samples × n_models)
    meta.fit(Z, y)

    # Retrain on full data
    For each base model h_j:
        h_j.fit(X, y)

function predict(X_new):
    Z_new = [h_j.predict(X_new) for all h_j]  # n_samples × n_models
    Return meta.predict(Z_new)
```

## 5. Assumptions & When to Use
- Base models should be diverse (different algorithms or different hyperparameters). Stacking identical models provides no benefit.
- The meta-model should be simple to avoid overfitting on the small meta-feature dataset (e.g., logistic regression for classification, ridge regression for regression).
- **Best for:** competitions (Kaggle) where squeezing the last few percent of accuracy matters. Also useful when you have multiple strong models and don't want to choose between them.
- Not ideal when prediction speed is critical (each base model must run).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Often achieves best accuracy of any ensemble method | High computational cost (K × M models trained) |
| Combines strengths of different algorithms | Complex to implement and debug |
| Reduces both bias and variance | Prone to overfitting if meta-model is too complex |
| Flexible — any base/meta model combination | Less interpretable than individual models |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training | O(K × M × t) where t = single model training time | O(M × model_size + K × meta_feature_matrix) |
| Prediction | O(M × predict_time + meta_predict_time) | O(M × model_size) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `base_estimators` | List of base model instances | Choose diverse models (linear, tree, kernel, etc.) |
| `meta_estimator` | Model trained on meta-features | Keep simple (linear or shallow tree) to avoid overfitting |
| `n_folds` | CV folds for generating meta-features | 5 or 10 is standard. More folds = less bias, more compute. |

## 9. Implementation Notes
- Out-of-fold predictions are generated using K-fold cross-validation to prevent the meta-model from seeing the same data the base models trained on.
- `clone_estimator` uses `copy.deepcopy` to create fresh model instances for each fold — each fold gets an untrained copy.
- For classification, meta-features are rounded to integers (class labels) before training the meta-model.
- For prediction, base model predictions are averaged across folds (K predictions per sample averaged to one value per base model).
- This implementation is fully generic — any model with `fit`/`predict` can be used as a base or meta estimator.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Stacking Accuracy: ~0.90-0.98
  Base (Bagging) Accuracy: ~0.85-0.95
  [sklearn] Accuracy: ~0.90-0.98
  Stacking RMSE: ~0.10-0.20
  [sklearn] RMSE: ~0.10-0.20
```

## 11. Interview Q&A

**Q1: Why do we need cross-validation for the meta-features? Why not just train base models on the full training set and predict the same set?**
> If base models train and predict on the same data, their predictions will be overconfident (overfit). The meta-model would learn to trust overly optimistic base model predictions. Using out-of-fold predictions (or a held-out validation set) gives the meta-model an honest view of how each base model performs on unseen data.

**Q2: What kind of meta-model works best?**
> Simple models work best: logistic regression (for classification), ridge regression or a shallow tree (for regression). Complex meta-models tend to overfit the small meta-feature dataset (only n_samples × M rows). In Kaggle, linear models with L1 regularisation (LASSO) are popular meta-models.

**Q3: Can you stack more than two levels?**
> Yes, you can build deep stacking hierarchies (e.g., stack 3 base models, then stack the output with another model, then a final meta-model). This is called "Deep Stacking" but is rarely used because it adds complexity with diminishing returns and increased overfitting risk.

**Q4: How is stacking different from bagging and boosting?**
> Bagging trains the same model type on different data subsets (parallel). Boosting trains the same model type sequentially fixing errors. Stacking trains *different* model types and learns to combine them. Stacking is the most general and flexible ensemble method.

**Q5: What is "blending" and how does it differ from stacking?**
> Blending uses a single hold-out validation set (e.g., 10% of data) instead of K-fold cross-validation to generate meta-features. It's a simpler, faster version of stacking. Blending is less prone to data leakage but uses less data to train the base models (since part of the data is held out).

## 12. Further Reading
- Wolpert, D. H. (1992). "Stacked Generalization." Neural Networks, 5(2), 241–259.
- Breiman, L. (1996). "Stacked Regressions." Machine Learning, 24(1), 49–64.
- Chapter 9 of "The Elements of Statistical Learning" by Hastie et al.
- Kaggle Ensembling Guide — https://mlwave.com/kaggle-ensembling-guide/
