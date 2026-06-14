# Stochastic Gradient Descent (SGD)

> **Category:** Optimization Algorithms

---

## 1. One-Line Summary
Stochastic Gradient Descent updates parameters using the gradient computed from **one randomly chosen training sample at a time**, making it much faster per step than Batch GD and capable of online learning.

## 2. Intuition
Instead of surveying the entire hillside before taking a step (Batch GD), imagine taking a quick look at just one spot beneath your feet and moving in that direction. Your step might be a bit off occasionally, but because you take hundreds of steps in the time it takes Batch GD to take one, you still reach the valley floor — often faster.

The noise from using single samples can actually help you bounce out of shallow local minima and find better solutions.

## 3. The Math

**Per-sample loss (quadratic error):**

$$J_i(\theta) = \frac{1}{2} (\hat{y}_i - y_i)^2$$

**Gradient for a single sample i:**

$$\nabla J_i(\theta) = x_i^T (x_i \theta - y_i)$$

**Parameter update:**

$$\theta := \theta - \eta \cdot \nabla J_i(\theta)$$

| Symbol | Meaning |
|--------|---------|
| θ | Parameter vector (weights) |
| x_i | Single feature vector (including bias) |
| y_i | Single target value |
| η | Learning rate (step size) |

## 4. Pseudocode
```
function train(X, y, η, epochs):
    initialise θ = 0
    for epoch = 1 ... epochs:
        shuffle(X, y)  // random permutation
        for i = 1 ... n:
            y_pred = X[i] @ θ
            error = y_pred - y[i]
            gradient = X[i] * error
            θ = θ - η * gradient
    return θ
```

## 5. Assumptions & When to Use
- **Loss function is differentiable** for each individual sample.
- **Samples are i.i.d.** — shuffling removes correlation between consecutive updates.
- **Best when:** datasets are very large (> 100K samples), for online/streaming learning, or when you want fast initial progress.
- **Not ideal for:** problems requiring smooth, monotonic convergence or very small datasets where noise is problematic.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Fast per-iteration — O(m) per update regardless of dataset size | Loss curve is noisy — doesn't decrease monotonically |
| Can escape shallow local minima due to noise | Needs a decaying learning rate schedule for convergence |
| Supports online / streaming learning | Harder to parallelise effectively |
| Often finds better solutions for non-convex problems | Less efficient on small datasets |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| One epoch (n updates) | O(n · m) | O(m) for the gradient |
| One single update | O(m) | O(m) |
| Prediction | O(n · m) | O(n) |

where n = samples, m = features. Each update is very cheap.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` (η) | Step size for each update | Start with 0.01. Use a learning rate schedule (e.g., η / (1 + decay·t)) for convergence. |
| `n_epochs` | Number of passes over the data | Monitor loss on a validation set; stop when it plateaus. |

## 9. Implementation Notes
- Data is shuffled at the start of each epoch to remove correlation between consecutive samples.
- The gradient for a single sample is `x_i * error` (no averaging needed since n=1).
- A small, fixed learning rate works for demonstration; in practice use a decaying schedule: `η_t = η₀ / (1 + λ·t)`.
- Each epoch does n updates, which is why SGD can make rapid initial progress.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
=======================================================
  Stochastic Gradient Descent — Linear Regression
=======================================================
  Epoch  1  |  Loss: 1.148933
  Epoch  2  |  Loss: 0.682099
  Epoch  3  |  Loss: 0.530872
  Epoch  4  |  Loss: 0.456074
  Epoch  5  |  Loss: 0.404256
  Epoch  6  |  Loss: 0.352343
  Epoch  7  |  Loss: 0.313564
  Epoch  8  |  Loss: 0.297112
  Epoch  9  |  Loss: 0.278675
  Epoch 10  |  Loss: 0.272752

  True:      y = 4 + 3.0x
  Learned:   y = 3.9976 + 2.8115x
  Test MSE:  0.277768
  [sklearn]  Intercept: 4.0535, Coef: 2.7558, MSE: 0.267701
  ✅ SGD result is close to sklearn!
```

## 11. Interview Q&A

**Q1: Why is SGD faster than Batch GD per epoch?**
> Both are O(n·m) per epoch, but SGD makes n updates per epoch vs. BGD's 1. In practice, SGD makes rapid early progress because it updates parameters after every single sample, while BGD waits for the full gradient.

**Q2: Why does the SGD loss curve oscillate?**
> Each update uses the gradient from a single sample, which is a noisy estimate of the true gradient. Different samples point in slightly different directions, causing the loss to bounce around.

**Q3: How does learning rate decay help SGD?**
> A fixed learning rate causes the parameters to bounce around the minimum without settling. Decaying the rate shrinks the step size over time, allowing fine-grained convergence — like turning down the volume on the noise.

**Q4: When would you choose SGD over Adam?**
> SGD with momentum and a good schedule can sometimes generalise better for deep learning (e.g., image classification). Adam adapts the learning rate per parameter, which can sometimes lead to worse generalisation.

**Q5: What's the difference between epoch and iteration in SGD?**
> An **epoch** is one full pass through the dataset (n updates). An **iteration** is a single parameter update (using one sample). So `epochs × n = total iterations`.

## 12. Further Reading
- "Stochastic Gradient Descent" — Léon Bottou, 2010
- Chapter 8 of "Deep Learning" by Goodfellow, Bengio, Courville
- Wikipedia: Stochastic Gradient Descent — https://en.wikipedia.org/wiki/Stochastic_gradient_descent
