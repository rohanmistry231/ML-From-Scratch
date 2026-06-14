# Mini-Batch Gradient Descent

> **Category:** Optimization Algorithms

---

## 1. One-Line Summary
Mini-Batch Gradient Descent (MBGD) updates parameters using the gradient computed over a **small random subset** (mini-batch) of training samples, balancing the stability of Batch GD with the speed of SGD.

## 2. Intuition
Batch GD is like surveying the whole hillside before stepping — accurate but slow. SGD is like glancing at one spot — fast but wobbly. Mini-Batch GD is the middle ground: you look at a small patch of ground (say 16–64 spots), get a reasonably good sense of "down", and take a confident step.

This is the most commonly used variant of gradient descent in practice, especially for deep learning, because it allows vectorised operations on a small batch while keeping the per-step cost manageable.

## 3. The Math

**Mini-batch loss:**

$$J_{\mathcal{B}}(\theta) = \frac{1}{2b} \sum_{i \in \mathcal{B}} (\hat{y}_i - y_i)^2$$

**Gradient over a mini-batch:**

$$\nabla J_{\mathcal{B}}(\theta) = \frac{1}{b} X_{\mathcal{B}}^T (X_{\mathcal{B}} \theta - y_{\mathcal{B}})$$

**Parameter update:**

$$\theta := \theta - \eta \cdot \nabla J_{\mathcal{B}}(\theta)$$

| Symbol | Meaning |
|--------|---------|
| θ | Parameter vector (weights) |
| ℬ | Mini-batch of indices |
| b = |ℬ| | Batch size |
| X_ℬ | Feature rows in the mini-batch (b × m) |
| η | Learning rate |

## 4. Pseudocode
```
function train(X, y, η, batch_size, epochs):
    initialise θ = 0
    for epoch = 1 ... epochs:
        shuffle(X, y)
        for each mini-batch (X_b, y_b) of size b:
            y_pred = X_b @ θ
            error = y_pred - y_b
            gradient = (X_bᵀ @ error) / b
            θ = θ - η * gradient
    return θ
```

## 5. Assumptions & When to Use
- **Loss function is differentiable** over any subset of data.
- **Best when:** datasets are large (10K+ samples) and you want faster training than BGD with more stability than SGD.
- **Batch size is typically 32–256** — power-of-two sizes for hardware efficiency.
- **Not ideal for:** very small datasets (BGD is simpler) or streaming (pure SGD is better).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Faster per epoch than BGD — fewer gradient computations per update | Batch size is an extra hyperparameter to tune |
| More stable convergence than SGD — lower variance updates | Still requires loading batches from memory (I/O overhead) |
| Enables vectorised matrix operations (NumPy is fast with b×m matrices) | Less theoretically studied than BGD and SGD |
| Most popular choice for deep learning in practice | Small batches may still be noisy; large batches are computationally heavy |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| One mini-batch update | O(b · m) | O(b · m) for the batch + O(m) for params |
| One epoch (n/b updates) | O(n · m) | O(b · m) at a time |

where n = samples, m = features, b = batch size. The batch fits in cache/memory.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `learning_rate` (η) | Step size for each update | Same as BGD: try 0.1, 0.01, 0.001. |
| `batch_size` (b) | Number of samples per gradient computation | Typical: 32, 64, 128, 256. Smaller → noisier; larger → more memory. |
| `n_epochs` | Number of passes over the data | Monitor loss on validation set. |

## 9. Implementation Notes
- The batch size is a power of 2 (e.g., 16, 32, 64, 128) for hardware alignment, though NumPy works with any size.
- Data is shuffled each epoch so batches don't see samples in a fixed order.
- The gradient is averaged over the batch (`/ b`), making the update magnitude independent of the batch size.
- The MBGD update rule is identical to BGD; only the amount of data differs.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
=======================================================
  Mini-Batch Gradient Descent — Linear Regression
=======================================================
  Epoch 10  |  Loss: 0.280599
  Epoch 20  |  Loss: 0.267520
  Epoch 30  |  Loss: 0.266508
  Epoch 40  |  Loss: 0.266328
  Epoch 50  |  Loss: 0.266305

  True:      y = 4 + 3.0x
  Learned:   y = 4.0541 + 2.7560x
  Test MSE:  0.267749
  [sklearn]  Intercept: 4.0535, Coef: 2.7558, MSE: 0.267701
  ✅ MBGD result matches sklearn closely!
```

## 11. Interview Q&A

**Q1: How does mini-batch size affect training?**
> Small batches (1–32) → noisy updates, fast per-step, can generalise better. Large batches (256+) → smoother updates, better hardware utilisation, but may converge to sharper minima with worse test performance.

**Q2: Why are batch sizes often powers of 2?**
> Hardware (GPUs, CPU cache lines) works more efficiently with power-of-2 memory alignments. NumPy and BLAS libraries also benefit from aligned access patterns.

**Q3: Is MBGD different from BGD in terms of the update rule?**
> The update rule is identical — `θ -= η * gradient`. The only difference is that MBGD computes the gradient on a subset of data while BGD uses all data.

**Q4: What is a "mini-batch epoch"?**
> One epoch means the model has seen every training sample exactly once. With MBGD, an epoch consists of n/b mini-batch updates.

**Q5: When would you increase the batch size during training?**
> Some schedulers (e.g., "batch size doubling") increase the batch size over time to get stable, accurate gradients near the optimum, similar to decaying the learning rate.

## 12. Further Reading
- "Mini-Batch Gradient Descent" — Ilya Sutskever, CS231n notes
- Chapter 8 of "Deep Learning" by Goodfellow, Bengio, Courville
- Wikipedia: Stochastic Gradient Descent (section on Mini-Batch) — https://en.wikipedia.org/wiki/Stochastic_gradient_descent
