# Gaussian Naive Bayes

> **Category:** Supervised Learning — Classification

---

## 1. One-Line Summary
Gaussian Naive Bayes applies Bayes' theorem with the "naive" assumption of feature independence, modeling each feature's likelihood as a Gaussian (normal) distribution per class.

## 2. Intuition
Imagine you're trying to identify a fruit as "apple" or "orange" based on its weight and color. You look at all the apples you've seen and compute the average weight and average color — and how much they vary. When a new fruit arrives, you ask: "How likely is this weight/color combo for an apple? How likely for an orange?" Then you multiply by how common each fruit is overall. The class with the highest product wins.

The "naive" part: you pretend weight and color are independent, even though they might not be. This simplification makes the math tractable.

## 3. The Math

**Bayes' Theorem:**
$$P(y \mid x) = \frac{P(y) \cdot P(x \mid y)}{P(x)}$$

**Gaussian likelihood:**
$$P(x_i \mid y) = \frac{1}{\sqrt{2\pi\sigma_y^2}} \exp\left(-\frac{(x_i - \mu_y)^2}{2\sigma_y^2}\right)$$

**Log-space (avoid underflow):**
$$\log P(y \mid x) = \log P(y) + \sum_{i=1}^{m} \log P(x_i \mid y) + \text{const}$$

## 4. Pseudocode
```
function fit(X, y):
    1. For each class c:
        a. Compute prior: P(c) = count(c) / n
        b. Compute mean μ_c of features in class c
        c. Compute variance σ²_c of features in class c
    2. Store μ_c, σ²_c, log(P(c)) for each class

function predict(X):
    1. For each sample x:
        a. For each class c:
            i.   log_likelihood = sum(log_gaussian_pdf(x_i, μ_c, σ²_c))
            ii.  log_posterior = log_prior[c] + log_likelihood
        b. Predict class with highest log_posterior
```

## 5. Assumptions & When to Use
- **Features are conditionally independent** given the class (naive assumption).
- **Features follow a Gaussian (normal) distribution** within each class.
- Works well with high-dimensional data where more complex models overfit.
- Good baseline classifier, especially for text classification with dense features.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Fast to train and predict (linear in features) | Independence assumption rarely holds |
| Works well with small datasets | Gaussian assumption may be wrong |
| Handles high-dimensional data well | Zero-frequency problem (handled by smoothing) |
| Naturally supports online learning | Correlated features can hurt performance |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training | O(n × m) | O(k × m) |
| Prediction | O(k × m) | O(k × m) |

where n = samples, m = features, k = classes.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `var_smoothing` | Additive constant to prevent zero variance | 1e-9 (default); increase if features have zero variance |

Very few hyperparameters — one of the simplest models.

## 9. Implementation Notes
- Computations are done in **log-space** to avoid numerical underflow when multiplying many small probabilities.
- The Gaussian PDF is computed in log form: `-0.5 * [log(2πσ²) + (x - μ)² / σ²]`.
- `var_smoothing` prevents division by zero when a feature has zero variance within a class.
- We use `np.var` (population variance) which is the MLE estimate for the Gaussian parameters.
- The `score()` method provides a convenience wrapper for accuracy.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Gaussian Naive Bayes — From Scratch

  Test accuracy:  ~0.90–0.98
  Class priors:   [0.5 0.5]
  Test accuracy:  ~0.90–0.98
  ✅ Results match sklearn!

  4-feature example with 3 classes
  Test accuracy:  ~0.90–1.00
  ✅ Results match sklearn!
```

## 11. Interview Q&A

**Q1: What does "naive" mean in Naive Bayes?**
> It assumes all features are conditionally independent given the class label. In reality, features are often correlated (e.g., "rain" and "umbrella" are correlated when predicting "weather"). Despite this strong simplification, Naive Bayes often works surprisingly well.

**Q2: Why do we use log-probabilities instead of raw probabilities?**
> Multiplying many small probabilities (e.g., 0.01 × 0.02 × 0.01 = 0.000002) causes floating-point underflow in computers. Adding log-probabilities avoids this: log(0.01) + log(0.02) + log(0.01) = -4.6 - 3.9 - 4.6 = -13.1, which is numerically stable.

**Q3: How does Gaussian NB differ from Multinomial NB?**
> Gaussian NB assumes continuous features follow a normal distribution. Multinomial NB assumes features are discrete counts (e.g., word counts). Gaussian NB computes means and variances; Multinomial NB computes feature frequencies with Laplace smoothing.

**Q4: When would Naive Bayes fail?**
> When features are strongly correlated (e.g., duplicate features), the independence assumption causes the model to "double-count" evidence, making predictions overconfident. Also, if the Gaussian assumption is badly wrong (e.g., multimodal distributions), performance suffers.

**Q5: Is Naive Bayes a generative or discriminative model?**
> Generative. It models P(X, y) = P(y) * P(X|y), the joint distribution. This allows it to generate new samples and handle missing data naturally. Contrast with discriminative models (e.g., logistic regression) that directly model P(y|X).

## 12. Further Reading
- Andrew Ng's CS229 — Generative Learning Algorithms lecture
- Wikipedia: Naive Bayes classifier — https://en.wikipedia.org/wiki/Naive_Bayes_classifier
- "The Elements of Statistical Learning" by Hastie et al. — Chapter 6
- Scikit-learn documentation on GaussianNB — https://scikit-learn.org/stable/modules/naive_bayes.html
