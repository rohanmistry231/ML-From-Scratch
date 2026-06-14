# Single-Layer Perceptron

> **Category:** Neural Networks — Binary Classification

---

## 1. One-Line Summary
A single-layer perceptron is the simplest neural network — one neuron with a sigmoid activation that learns a linear decision boundary via gradient descent, equivalent to logistic regression.

## 2. Intuition
Imagine you're trying to separate red and blue points on a 2D board with a straight line. The perceptron starts with a random line and nudges it every time it misclassifies a point — pulling the line toward the wrong points until it settles on a good split.

It's like adjusting a seesaw: each misclassified point pushes the line a little, and over many iterations the line finds the balance that best separates the two classes.

## 3. The Math

**Forward pass:**

$$z = Xw + b$$

$$\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$$

**Binary cross-entropy loss:**

$$J(w, b) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$

**Gradient descent update:**

$$w := w - \alpha \cdot \frac{1}{n} X^T (\hat{y} - y)$$

| Symbol | Meaning |
|--------|---------|
| X | Feature matrix (n_samples × n_features) |
| y | True labels in {0, 1} |
| ŷ | Predicted probability |
| w | Weight vector |
| b | Bias term |
| α | Learning rate |
| σ | Sigmoid activation |

## 4. Pseudocode
```
function fit(X, y):
    1. Add bias column of ones to X
    2. Initialize weights randomly (small values)
    3. For each epoch:
        a. Compute logits: z = X · w
        b. Apply sigmoid: ŷ = σ(z)
        c. Compute cross-entropy loss
        d. Compute gradient: dw = (1/n) X^T (ŷ - y)
        e. Update: w = w - α · dw
    4. Return learned weights

function predict(X):
    1. Add bias column
    2. Return σ(X · w) >= 0.5
```

## 5. Assumptions & When to Use
- **Linearly separable** or nearly separable data — the perceptron can only learn linear decision boundaries.
- **When to use:** As a baseline classifier, for binary classification with cleanly separable classes, or when interpretability matters.
- **When to avoid:** Non-linear problems (use MLP or kernel methods), multi-class (use softmax).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Simple, interpretable, fast | Only linear decision boundaries |
| Low memory footprint | Sensitive to feature scaling |
| Guaranteed convergence for separable data | No probabilistic calibration guarantee |
| Great educational starting point | Outperformed by logistic regression in practice |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training (per epoch) | O(nm) | O(m) |
| Prediction | O(m) | O(1) |

where n = samples, m = features.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` | Step size for gradient descent | Start at 0.01–0.1. Reduce if loss diverges. |
| `n_iter` | Number of training epochs | Increase until loss plateaus. Watch for overfitting. |
| `fit_intercept` | Whether to learn a bias term | Almost always True. |

## 9. Implementation Notes
- Uses sigmoid activation with binary cross-entropy loss (not the original step-function perceptron) for probabilistic outputs and gradient-based training.
- Weights are initialized using Xavier-style uniform initialization: U(-1/√m, 1/√m).
- The derivative of sigmoid is combined with the BCE gradient: dJ/dw = (1/n) X^T (σ(z) - y).
- A bias column of ones is added internally so the user doesn't need to modify their data.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Test accuracy:  1.0000
  Test BCE loss:  0.1354
  Final training loss: 0.1043
```

## 11. Interview Q&A

**Q1: How is the modern perceptron different from Rosenblatt's original?**
> The original used a step-function activation (hard 0/1) with a binary update rule: if misclassified, add/subtract the input. The modern version uses sigmoid activation and gradient descent, making it identical to logistic regression.

**Q2: What happens if the data is not linearly separable?**
> Gradient descent will still minimize cross-entropy loss, but the decision boundary will be a best-effort linear split. The loss will plateau above zero. For non-separable data, use an MLP or kernel method.

**Q3: Why does the perceptron use sigmoid and not step function today?**
> Sigmoid is differentiable, enabling gradient-based optimization. The step function has zero gradient almost everywhere, making learning impossible with gradient descent.

**Q4: How does feature scaling affect the perceptron?**
> Unscaled features cause the loss landscape to be elongated, requiring a very small learning rate. Standardization (zero mean, unit variance) speeds up convergence significantly.

**Q5: Can a single-layer perceptron learn XOR?**
> No. XOR is not linearly separable — no single line can separate its four points. This limitation (proven by Minsky & Papert, 1969) motivated the development of multi-layer networks.

## 12. Further Reading
- Rosenblatt, F. (1958). "The Perceptron: A Probabilistic Model for Information Storage and Organization in the Brain"
- Minsky, M. & Papert, S. (1969). "Perceptrons" — analysis of limitations
- Stanford CS231n lecture notes on linear classification
- Wikipedia: Perceptron — https://en.wikipedia.org/wiki/Perceptron
