# Multi-Layer Perceptron (Backpropagation)

> **Category:** Neural Networks — Feedforward Classification / Regression

---

## 1. One-Line Summary
A multi-layer perceptron (MLP) is a feedforward neural network with one or more hidden layers, trained by backpropagating error gradients through the network to update all weights.

## 2. Intuition
Think of an MLP as a stack of feature detectors. The first hidden layer learns simple patterns (edges in images, basic combinations of inputs). The next layer learns patterns of those patterns (curves, shapes). Each layer builds on the previous one to represent increasingly abstract concepts.

Backpropagation is the learning mechanism: when the network makes a mistake, it sends the error backward through the layers, asking each neuron "how much did you contribute to this error?" and adjusting its connections proportionally.

## 3. The Math

**Forward pass for layer l:**

$$Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}$$

$$A^{[l]} = g^{[l]}(Z^{[l]})$$

**Mean Squared Error loss:**

$$J = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2$$

**Backpropagation (output layer → input layer):**

$$\delta^{[L]} = \frac{\partial J}{\partial Z^{[L]}} = \frac{2}{n} (A^{[L]} - y) \odot g'^{[L]}(Z^{[L]})$$

$$\delta^{[l]} = (\delta^{[l+1]} W^{[l+1]^T}) \odot g'^{[l]}(Z^{[l]})$$

$$\frac{\partial J}{\partial W^{[l]}} = A^{[l-1]^T} \delta^{[l]} \quad\quad \frac{\partial J}{\partial b^{[l]}} = \sum \delta^{[l]}$$

| Symbol | Meaning |
|--------|---------|
| A^{[l]} | Activation at layer l |
| W^{[l]}, b^{[l]} | Weights and biases at layer l |
| g^{[l]} | Activation function at layer l |
| ⊙ | Element-wise multiplication |
| δ^{[l]} | Error signal at layer l |

## 4. Pseudocode
```
function forward(X):
    A = X
    For each layer l:
        Z_l = A · W_l + b_l
        A = activation(Z_l)
    Return A (final output)

function backward(X, y, cache):
    Compute output error gradient
    For each layer reversed:
        Compute weight gradient: dW = A_prev^T · dZ
        Compute bias gradient: db = sum(dZ)
        Update weights: W = W - α · dW
        Propagate error: dA_prev = dZ · W^T

function fit(X, y):
    Initialize weights
    For each epoch:
        Forward pass → predictions
        Compute loss
        Backward pass → update weights
```

## 5. Assumptions & When to Use
- **Non-linear relationships** between features and target.
- **When to use:** Classification/regression with complex patterns, image recognition, speech, NLP.
- **When to avoid:** Very small datasets (linear models may generalize better), when interpretability is critical, or when simpler models suffice.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Universal function approximator | Can overfit without regularization |
| Learns hierarchical features | Many hyperparameters to tune |
| Works for both classification and regression | Training can be slow on large nets |
| Extensible to deep architectures | Suffers from vanishing/exploding gradients |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Forward pass | O(n · Σ(l_{i}·l_{i+1})) | O(Σ l_i) |
| Backward pass | O(n · Σ(l_{i}·l_{i+1})) | O(Σ l_i) |
| Per epoch | O(n · Σ(l_{i}·l_{i+1})) | O(Σ(l_i · l_{i+1})) |

where l_i = neurons in layer i.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `hidden_layer_sizes` | Number and size of hidden layers | Start with (64, 32). More layers → more capacity. |
| `learning_rate` | Step size for gradient descent | 0.001–0.1. Too high → divergence; too low → slow. |
| `n_iter` | Number of training epochs | Increase until loss plateaus. |
| `activation` | Hidden layer activation (relu/sigmoid) | ReLU is standard for deep networks. |
| `output_activation` | Output activation | Sigmoid for binary classification, linear for regression. |

## 9. Implementation Notes
- Xavier (Glorot) uniform initialization prevents activations from exploding/vanishing in deep networks: W ~ U(-√(6/(n_in+n_out)), √(6/(n_in+n_out))).
- Uses ReLU for hidden layers (avoids vanishing gradient) and sigmoid/linear for output.
- The backpropagation implementation computes dA first (gradient w.r.t. activations), then dZ = dA ⊙ g'(Z). For the output layer with sigmoid + MSE, the formula A - y already incorporates the derivative.
- Supports arbitrary depth via the list-based weight storage.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Test accuracy:  0.9000
  Final training loss: 0.0720
```

## 11. Interview Q&A

**Q1: What is the vanishing gradient problem and how does ReLU help?**
> In deep networks, repeated multiplication by small gradients causes the signal to approach zero in early layers, preventing learning. ReLU's gradient is 0 or 1 — the 1 gradient doesn't shrink, so it avoids saturation in the positive region.

**Q2: Why can't we use a linear activation in hidden layers?**
> Stacking linear layers is equivalent to a single linear layer (composition of linear functions is linear). Non-linear activations are necessary for the network to learn non-linear functions.

**Q3: What is the difference between batch gradient descent and stochastic gradient descent (SGD)?**
> Batch GD computes gradients over the entire dataset per update (stable but slow). SGD computes gradients on one sample (noisy but fast). Mini-batch GD is the practical middle ground.

**Q4: What happens if the learning rate is too high / too low?**
> Too high: loss diverges (oscillates or explodes). Too low: convergence is extremely slow or gets stuck in a local minimum. Use learning rate schedules or adaptive methods (Adam) in practice.

**Q5: How does the number of hidden layers affect the model?**
> More layers → more capacity to learn complex functions, but higher risk of overfitting and harder optimization. Start with 1-2 hidden layers and increase only if needed.

## 12. Further Reading
- Rumelhart, Hinton & Williams (1986). "Learning representations by back-propagating errors"
- Goodfellow, Bengio & Courville. "Deep Learning" — Chapters 6–7
- Stanford CS231n lecture notes on neural networks
- Wikipedia: Backpropagation — https://en.wikipedia.org/wiki/Backpropagation
