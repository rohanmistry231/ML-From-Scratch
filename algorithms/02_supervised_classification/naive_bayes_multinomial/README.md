# Multinomial Naive Bayes

> **Category:** Supervised Learning — Classification

---

## 1. One-Line Summary
Multinomial Naive Bayes applies Bayes' theorem to discrete count data (e.g., word counts), modeling the likelihood of each feature as a multinomial distribution with Laplace smoothing.

## 2. Intuition
Think of spam detection: you count how often each word appears in spam vs. non-spam emails. A new email comes in — you count its words and ask: "How likely is this word-count vector for spam? How likely for non-spam?" Multiply by the spam prevalence, and you get your answer.

"Naive" means we assume word occurrences are independent — a gross simplification, but it works remarkably well for text.

## 3. The Math

**Bayes' Theorem:**
$$P(y \mid x) = \frac{P(y) \cdot P(x \mid y)}{P(x)}$$

**Multinomial likelihood with Laplace smoothing:**
$$P(x_i \mid y) = \frac{N_{yi} + \alpha}{N_y + \alpha \cdot m}$$

where:
- N_yi = count of feature i in all samples of class y
- N_y = total count of all features in class y
- α = smoothing parameter (1.0 = Laplace)
- m = number of features

**Log-space prediction:**
$$\log P(y \mid x) = \log P(y) + \sum_{i=1}^{m} x_i \cdot \log P(x_i \mid y)$$

## 4. Pseudocode
```
function fit(X, y):
    1. For each class c:
        a. Compute prior: P(c) = count(c) / n
        b. Sum feature counts in class c
        c. Apply Laplace smoothing: (count_i + α) / (total + α * m)
        d. Store log(P(feature_i | c)) for each feature
    2. Store log-priors and log-feature-probs

function predict(X):
    1. For each sample x:
        a. For each class c:
            i.   log_posterior = log_prior[c] + sum(x * log_prob_c)
        b. Predict class with highest log_posterior
```

## 5. Assumptions & When to Use
- **Features are discrete counts** — typically word counts or term frequencies.
- **Features are conditionally independent** given the class.
- Designed for **text classification** (spam detection, sentiment analysis, topic categorization).
- Works well with high-dimensional sparse data.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Very fast to train and predict | Independence assumption often wrong |
| Handles high-dimensional sparse data well | Only works with count-like features |
| Works with small datasets | Zero-frequency problem (handled by α) |
| Online learning is straightforward | Sensitive to document length (use normalized counts) |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training | O(n × m) | O(k × m) |
| Prediction | O(k × m) | O(k × m) |

where n = samples, m = features, k = classes.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `alpha` | Laplace (additive) smoothing parameter | 1.0 (default, Laplace). Try 0.01–1.0; higher = more smoothing |

Only one real hyperparameter — very simple model.

## 9. Implementation Notes
- Expects **non-negative integer count data** as input.
- Uses **Laplace smoothing** (`alpha=1.0`) to ensure no feature probability is ever zero.
- All computations are in **log-space** to prevent floating-point underflow.
- The prediction formula is `log_prior + X @ log_probs.T` — a simple dot product, which is very fast.
- The `score()` method provides accuracy as a convenience.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Multinomial Naive Bayes — From Scratch

  Test accuracy:  ~0.80–0.95
  Feature log-probabilities (first class):
    [~0.4, ~0.3, ~0.1, ~0.1, ~0.1]
  [sklearn] accuracy:  ~0.80–0.95
  ✅ Results match sklearn!

  Binary classification
  Test accuracy:  ~0.80–1.00
  [sklearn] accuracy:  ~0.80–1.00
  ✅ Results match sklearn!
```

## 11. Interview Q&A

**Q1: What is the Laplace smoothing parameter α and why is it needed?**
> α prevents zero probabilities. Without smoothing, if a word never appeared in training for class "spam" but appears in a test email, its zero probability would make the entire spam probability zero — regardless of other words. α = 1.0 (Laplace) adds a pseudo-count of 1 to every feature, ensuring non-zero probabilities.

**Q2: How does Multinomial NB differ from Bernoulli NB?**
> Multinomial NB counts how many times each word appears (frequency). Bernoulli NB simply checks if a word appears at least once (binary presence/absence). Multinomial is generally better for longer documents where frequency matters.

**Q3: Why is log-space used in prediction?**
> Multiplying many small probabilities (e.g., 0.001 × 0.002 × ...) quickly underflows to zero in floating point. Adding log-probabilities stays stable. Also, the log-space computation uses a dot product (`log_prior + X @ log_probs.T`), which is vectorized and fast.

**Q4: What types of features work with Multinomial NB?**
> Non-negative discrete count features. Common examples: word counts in documents (bag-of-words), TF-IDF values (if kept non-negative), and integer feature counts. Continuous or negative features are not appropriate.

**Q5: How do you handle words in the test set that weren't in training?**
> Laplace smoothing handles this implicitly — unknown words get the smoothed probability based on class totals. In practice, you should use the same feature vocabulary for both training and test, and simply ignore unknown words.

## 12. Further Reading
- Wikipedia: Naive Bayes classifier — https://en.wikipedia.org/wiki/Naive_Bayes_classifier
- "Introduction to Information Retrieval" by Manning, Raghavan, Schütze — Chapter 13
- Scikit-learn MultinomialNB documentation — https://scikit-learn.org/stable/modules/naive_bayes.html
- "The Elements of Statistical Learning" by Hastie et al. — Chapter 6
