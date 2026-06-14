# Batch Gradient Descent

> **Category:** Optimization Algorithms

---

## 1. One-Line Summary
Batch Gradient Descent (BGD) iteratively updates model parameters by taking a step proportional to the negative gradient of the loss function, computed over the **entire training dataset** at each step.

## 2. Intuition
Imagine you're standing on a hill in thick fog and need to find the bottom of the valley. You feel the ground beneath your feet to determine which way is down — but instead of checking one spot, you survey the entire hillside and then take one big, deliberate step. That's Batch GD: you look at every data point, compute the average downward direction, and move once.

Because you use all the data, each step is very accurate (low variance), but it's expensive — surveying the whole hillside takes time, especially if the hill is very large.

## 3. The Math

**Model prediction (linear regression):**

$$\hat{y} = X\theta$$

**Loss function (Mean Squared Error):**

$$J(\theta) = \frac{1}{2n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2$$

**Gradient of the loss:**

$$\nabla J(\theta) = \frac{1}{n} X^T (X\theta - y)$$

**Parameter update (one step):**

$$\theta := \theta - \eta \cdot \nabla J(\theta)$$

| Symbol | Meaning |
|--------|---------|
| θ | Parameter vector (weights) |
| X | Feature matrix (n × m), with bias column |
| y | Target vector (n × 1) |
| η | Learning rate (step size) |
| n | Number of training samples |
| m | Number of features |

## 4. Pseudocode
```
function train(X, y, η, epochs):
    initialise θ = 0
    for epoch = 1 ... epochs:
        y_pred = X @ θ
        error = y_pred - y
        gradient = (Xᵀ @ error) / n
        θ = θ - η * gradient
    return θ
```

## 5. Assumptions & When to Use
- **Loss function is differentiable** — the gradient must exist everywhere.
- **Dataset fits in memory** — the entire dataset must be loaded at once.
- **Best when:** the dataset is small to moderately sized (< ~10K samples) and you want smooth, deterministic convergence.
- **Not ideal for:** very large datasets (each epoch is O(n) in both time and memory) or streaming/online learning.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Stable, smooth convergence — loss decreases monotonically for convex problems | Slow on large datasets — each step uses all samples |
| Deterministic update — no randomness from shuffling or sampling | Redundant computation for similar samples |
| Easy to implement and debug | Cannot be used for online / streaming learning |
| Well-understood theoretically | Needs the entire dataset in memory |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| One epoch (full pass) | O(n · m) | O(n · m) for the dataset |
| Prediction | O(n · m) | O(n) for the output |

where n = samples, m = features. Each epoch touches every sample exactly once.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` (η) | Step size for each update | Too large → divergence. Too small → slow convergence. Try log-scale: 1, 0.1, 0.01, 0.001. |
| `n_iterations` | Number of full passes over the data | Monitor loss curve; stop when it plateaus. |

## 9. Implementation Notes
- The gradient is averaged over all samples (`/ n`) so that the step size is independent of the dataset size.
- We add a bias column of ones to X internally so the intercept is learned as just another weight.
- A fixed random seed (`np.random.seed(42)`) is used in the example for reproducibility.
- No momentum or adaptive learning rate — BGD is the simplest possible gradient-based optimiser.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
=======================================================
  Batch Gradient Descent — Linear Regression
=======================================================
  Epoch  50  |  Loss: 0.308648
  Epoch 100  |  Loss: 0.267798
  Epoch 150  |  Loss: 0.266316
  Epoch 200  |  Loss: 0.266305

  True:      y = 4 + 3.0x
  Learned:   y = 4.0535 + 2.7558x
  Test MSE:  0.267701
  [sklearn]  Intercept: 4.0535, Coef: 2.7558, MSE: 0.267701
  ✅ BGD result matches sklearn closely!

  Loss over 200 epochs — first: 50.5889, last: 0.266305
```

## 11. Interview Q&A

**Q1: How is Batch GD different from Stochastic GD?**
> Batch GD computes the gradient using ALL training samples before making one update. SGD computes the gradient using ONE random sample per update. BGD is smoother but slower per epoch; SGD is noisy but makes many more updates per epoch and can escape shallow local minima.

**Q2: What happens if the learning rate is too high?**
> The loss will diverge (oscillate or blow up to infinity). The algorithm may skip over the minimum entirely. A good learning rate should cause the loss to decrease steadily, then plateau.

**Q3: Why do we average the gradient over n samples?**
> Averaging makes the update size independent of the dataset size. Without averaging, doubling the dataset would double the gradient magnitude, requiring a different learning rate.

**Q4: Can BGD be used for non-convex problems?**
> Yes, but it may converge to a local minimum or saddle point rather than the global minimum. For non-convex problems (e.g., neural networks), adaptive methods like Adam are often preferred.

**Q5: What does "batch" refer to in Batch GD?**
> "Batch" means the entire dataset. It's the opposite of "mini-batch" (a subset) and "stochastic" (single sample). Some older literature calls this "full-batch" gradient descent.

## 12. Further Reading
- Andrew Ng's Stanford CS229 Lecture Notes — Gradient Descent
- Chapter 4 of "Hands-On Machine Learning" by Aurélien Géron
- Wikipedia: Gradient Descent — https://en.wikipedia.org/wiki/Gradient_descent
