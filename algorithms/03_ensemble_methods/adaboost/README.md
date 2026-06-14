# AdaBoost (SAMME)

> **Category:** Ensemble Methods

---

## 1. One-Line Summary
AdaBoost sequentially trains weak learners (usually decision stumps), each focusing more on samples misclassified by previous learners, and combines them via a weighted vote.

## 2. Intuition
Imagine you're studying for an exam with a group of friends. Each person takes a practice test. The ones who get questions wrong have to explain why they got them wrong, and the next test weights those harder questions more heavily. Over time, the group collectively learns to handle even the trickiest questions.

AdaBoost works similarly: it trains a weak learner (a simple decision stump — just one threshold on one feature), then increases the weight of the samples it got wrong. The next learner pays more attention to those hard cases. Each learner gets a "voice" (weight α) proportional to its accuracy. The final prediction is a weighted vote of all the learners.

## 3. The Math

Given training data $(x_1, y_1), ..., (x_n, y_n)$ with $y_i \in \{-1, +1\}$ (binary case).

**Initialize:** $w_i^{(1)} = \frac{1}{n}$ for all $i$.

**For $t = 1$ to $T$:**

1. Train a weak learner $h_t(x)$ on weighted data (minimising weighted error).
2. Compute weighted error: $\epsilon_t = \sum_{i: h_t(x_i) \neq y_i} w_i^{(t)}$
3. Compute learner weight: $\alpha_t = \frac{1}{2} \ln\left(\frac{1 - \epsilon_t}{\epsilon_t}\right)$
4. Update sample weights: $w_i^{(t+1)} = w_i^{(t)} \cdot \exp\left(-\alpha_t \cdot y_i \cdot h_t(x_i)\right)$
5. Normalise: $w_i^{(t+1)} \gets \frac{w_i^{(t+1)}}{\sum_j w_j^{(t+1)}}$

**SAMME extension (multi-class, K classes):**
$$\alpha_t = \frac{1}{2} \ln\left(\frac{1 - \epsilon_t}{\epsilon_t}\right) + \ln(K - 1)$$

**Final prediction:**
$$H(x) = \text{sign}\left(\sum_{t=1}^{T} \alpha_t \cdot h_t(x)\right)$$

## 4. Pseudocode
```
function fit(X, y):
    1. w = [1/n, 1/n, ..., 1/n]
    2. For t = 1 to n_estimators:
        a. Train stump h_t on X, y with weights w
        b. Compute weighted error ε_t
        c. α_t = 0.5 * ln((1 - ε_t) / ε_t) + ln(K - 1)
        d. w *= exp(-α_t * y * h_t(X))
        e. w /= sum(w)
        f. Store (h_t, α_t)

function predict(X):
    votes = Σ α_t * h_t(X)
    Return sign(votes)
```

## 5. Assumptions & When to Use
- Base learners should be *weak* but slightly better than random (accuracy > 0.5). Decision stumps (depth-1 trees) are the classic choice.
- Data should be clean — AdaBoost is sensitive to outliers since outlier weights can explode exponentially.
- **Best for:** binary classification problems where you want a simple, fast, accurate model.
- Not suitable for regression (without modifications). Not ideal when data is very noisy.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Very simple to implement (just decision stumps) | Sensitive to noisy data and outliers |
| No hyperparameter tuning needed for base learner | Can overfit if n_estimators is too large |
| Provably reduces training error exponentially | Weak learners must be better than random |
| Fast training and prediction | Not parallelisable (sequential by design) |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training | O(T × n × p) — T rounds, n samples, p features | O(T) for storing stumps and weights |
| Prediction | O(T × p) per sample | O(T) for model storage |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_estimators` | Number of boosting rounds | Increase until validation error plateaus. Typical range: 50–500. |

That's the only critical parameter — each weak learner is automatically a decision stump.

## 9. Implementation Notes
- The base learner is a `DecisionStump` that finds the best feature, threshold, and polarity (±1) to minimise the weighted error.
- SAMME (Stagewise Additive Modeling using a Multi-class Exponential loss) extends AdaBoost to K > 2 by adding ln(K − 1) to the alpha computation.
- Sample weights are initialised uniformly and updated multiplicatively. They are renormalised after each round to keep them as a valid distribution.
- The implementation handles binary and multi-class. For binary, the code maps labels to {−1, +1} internally.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  AdaBoost Accuracy: ~0.85-0.95
  [sklearn] Accuracy: ~0.85-0.95
  AdaBoost Multi-class Accuracy: ~0.85-0.95
  [sklearn] Accuracy: ~0.85-0.95
```

## 11. Interview Q&A

**Q1: Why does AdaBoost use decision stumps instead of deeper trees?**
> Boosting works by sequentially fixing the errors of the previous model. A weak learner that's only slightly better than random forces each round to focus on a "slice" of the data, creating diversity. Deep trees are already strong learners and would reduce the benefit of sequential correction.

**Q2: What happens if a weak learner has error > 0.5?**
> α becomes negative, meaning the model is worse than random. AdaBoost would invert its predictions (adding a negative weight effectively means "do the opposite"). In practice, stumps rarely achieve error > 0.5 on binary data unless the problem is fundamentally not separable.

**Q3: How sensitive is AdaBoost to outliers?**
> Very sensitive. Outliers that are consistently misclassified get exponentially increasing weights. After a few rounds, the booster may focus almost entirely on noise, leading to poor generalisation.

**Q4: What is the difference between AdaBoost and Gradient Boosting?**
> AdaBoost updates sample weights multiplicatively based on misclassification. Gradient Boosting views boosting as gradient descent in function space — it fits each new model to the *negative gradient* of the loss function. Gradient Boosting is more general (works with any differentiable loss).

**Q5: Does AdaBoost guarantee zero training error?**
> Yes, theoretically — if each weak learner has error < 0.5, the training error of AdaBoost decreases exponentially fast with T. In practice, it often achieves zero training error, which is why early stopping or limiting n_estimators is important to avoid overfitting.

## 12. Further Reading
- Freund, Y. & Schapire, R. E. (1997). "A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting." JCSS.
- Hastie et al. — "The Elements of Statistical Learning," Chapter 10.
- Wikipedia: AdaBoost — https://en.wikipedia.org/wiki/AdaBoost
