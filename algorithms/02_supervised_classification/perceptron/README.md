# Perceptron

> **Category:** Supervised Learning — Classification

---

## 1. One-Line Summary
The Perceptron is the simplest linear binary classifier that updates its weights whenever it misclassifies a sample, guaranteed to converge if the data is linearly separable.

## 2. Intuition
Imagine drawing a line between two groups of points. You start with a random line. If a point is on the wrong side, you nudge the line toward it. Keep doing this until all points are correctly classified. If the data is linearly separable (a line exists that separates the groups), this process is guaranteed to find it.

The Perceptron was the first artificial neural network (Frank Rosenblatt, 1957) — the foundation of modern deep learning.

## 3. The Math

**Decision function:**
$$\hat{y} = \text{sign}(X\theta + b)$$

**Update rule (when misclassified):**
$$\theta \leftarrow \theta + \eta \cdot y_i \cdot x_i$$

where `η` is the learning rate, and `y_i ∈ {-1, +1}` is the true label.

**Convergence theorem:** If the data is linearly separable with margin γ > 0, the Perceptron makes at most (R/γ)² mistakes, where R is the radius of the data.

## 4. Pseudocode
```
function fit(X, y):
    1. Map labels to {-1, +1}
    2. Add bias column if fit_intercept
    3. Initialize weights randomly
    4. For each epoch:
        a. For each sample (x_i, y_i):
            i.   If y_i * (θ · x_i) <= 0 (misclassified):
                    θ += η * y_i * x_i
        b. If no errors this epoch, CONVERGED — stop early
    5. Store θ

function predict(X):
    1. Add bias column
    2. Return sign(X · θ) as {0, 1}
```

## 5. Assumptions & When to Use
- **Data must be linearly separable** for guaranteed convergence.
- Works as a building block for neural networks and online learning.
- Good for educational purposes and understanding the origin of deep learning.
- Not practical for real-world problems without modification (use SVM or logistic regression instead).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Extremely simple and interpretable | Only converges for linearly separable data |
| Guaranteed convergence (if separable) | Never converges if data is not separable |
| Online learning — updates one sample at a time | Output is a hard class, not a probability |
| Foundation of modern neural networks | Sensitive to learning rate and initialization |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training (per epoch) | O(n × m) | O(m) |
| Prediction | O(n × m) | O(m) |

where n = samples, m = features. Usually converges in a few epochs if separable.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` | Step size for weight updates | 0.001–1.0; doesn't affect convergence guarantee, but affects speed |
| `n_iter` | Max epochs before stopping | 100–1000; early stops when no errors |
| `fit_intercept` | Whether to learn a bias term | Almost always True |
| `random_state` | Seed for weight init | Set for reproducibility |

## 9. Implementation Notes
- Labels are internally mapped to {-1, +1} for the update rule, then mapped back to {0, 1} for prediction.
- The model **early-stops** if an epoch has zero errors (converged).
- We initialize weights with small random values (`randn * 0.01`) rather than zeros to break symmetry.
- For non-separable data, the algorithm will never converge — it keeps oscillating. We track `errors_` per epoch to visualize this.
- The bias is handled internally via the `fit_intercept` parameter.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Perceptron — From Scratch

  Test accuracy:  1.0000 (separable)
  Epochs until convergence: ~5–20
  [sklearn] accuracy:  1.0000
  ✅ Results match sklearn!

  Non-separable data (noisy)
  Test accuracy:  ~0.85–0.95 (won't fully converge)
  Final epoch errors: > 0

  Errors per epoch (first 10): [15, 3, 1, 0, ...]
```

## 11. Interview Q&A

**Q1: What is the Perceptron Convergence Theorem?**
> It states that if the training data is linearly separable, the Perceptron algorithm will find a separating hyperplane in a finite number of steps. The number of mistakes is bounded by (R/γ)², where R is the radius of the data and γ is the margin.

**Q2: What happens if the data is NOT linearly separable?**
> The Perceptron will never converge — it will keep oscillating, continuously misclassifying some points. This is a major limitation. Modern solutions include the "Pocket" algorithm (keep the best weights seen so far) or switching to SVM/logistic regression.

**Q3: How does the Perceptron differ from logistic regression?**
> Perceptron outputs a hard class (0 or 1) with no confidence measure. Logistic regression outputs well-calibrated probabilities. Perceptron uses a step activation; logistic regression uses sigmoid. Logistic regression minimizes convex cross-entropy; Perceptron has no explicit loss minimization.

**Q4: Why is the Perceptron considered a "linear classifier"?**
> The decision boundary is a hyperplane defined by θ·x = 0. It can only separate classes with a straight line (or hyperplane) — it cannot learn XOR or other non-linear patterns without hidden layers (multilayer perceptron).

**Q5: How does the Perceptron relate to modern neural networks?**
> A single Perceptron is essentially one neuron. Stacking Perceptrons with non-linear activations gives us multi-layer perceptrons (MLPs), which can learn non-linear boundaries. Deep learning is essentially Perceptrons at scale with backpropagation.

## 12. Further Reading
- "Perceptron" by Frank Rosenblatt (1957) — original paper
- Chapter 4 of "Hands-On Machine Learning" by Géron
- Wikipedia: Perceptron — https://en.wikipedia.org/wiki/Perceptron
- Andrew Ng's CS229 lecture notes on Perceptron and large margin classification
