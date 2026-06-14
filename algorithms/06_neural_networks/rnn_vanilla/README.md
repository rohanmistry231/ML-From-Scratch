# Vanilla Recurrent Neural Network (RNN)

> **Category:** Neural Networks — Sequence Modeling

---

## 1. One-Line Summary
A vanilla RNN processes sequences one element at a time while maintaining a hidden state that acts as a "memory" of past inputs, trained via backpropagation through time (BPTT).

## 2. Intuition
Imagine reading a sentence word by word. You don't understand each word in isolation — you carry context from earlier words. The RNN's hidden state works the same way: at each time step, it combines the current input with the previous hidden state to produce both an output and a new hidden state.

This is like a ticking conveyor belt: each new item interacts with what's already on the belt, and the belt carries everything forward through time.

## 3. The Math

**Hidden state update:**

$$h_t = \tanh(x_t W_{xh} + h_{t-1} W_{hh} + b_h)$$

**Output at time t:**

$$y_t = h_t W_{hy} + b_y$$

**MSE loss over sequence:**

$$J = \frac{1}{T} \sum_{t=1}^{T} (y_t - \hat{y}_t)^2$$

**BPTT gradient for weight W (unfolded over T steps):**

$$\frac{\partial J}{\partial W} = \sum_{t=1}^{T} \frac{\partial J_t}{\partial W}$$

| Symbol | Meaning |
|--------|---------|
| x_t | Input at time step t |
| h_t | Hidden state at time step t |
| y_t | Output at time step t |
| W_{xh} | Input-to-hidden weights |
| W_{hh} | Hidden-to-hidden (recurrent) weights |
| W_{hy} | Hidden-to-output weights |
| T | Sequence length |

## 4. Pseudocode
```
function forward(x_seq):
    h = zeros(hidden_size)
    For t = 1 to T:
        h = tanh(x_t @ W_xh + h @ W_hh + b_h)
        y_t = h @ W_hy + b_y
    Return hidden_states, outputs

function backward(X, y_true, hidden_states, outputs):
    Initialize gradients to 0
    For t = T down to 1:
        dy = (y_t - y_true_t) / T
        dW_hy += h_{t-1}^T · dy
        d_h = dy @ W_hy^T + d_h_next
        d_tanh = d_h · tanh'(h_t)
        dW_xh += x_t^T · d_tanh
        dW_hh += h_{t-1}^T · d_tanh
        d_h_next = d_tanh @ W_hh^T
    Update all weights with gradients · lr

function fit(X, y):
    Initialize weights
    For each epoch:
        For each sequence:
            Forward → compute loss
            Backward → update weights
```

## 5. Assumptions & When to Use
- **Sequential/temporal structure** in the data — order matters.
- **Short-term dependencies** (vanilla RNN struggles with long sequences).
- **When to use:** Time series forecasting, simple sequence generation, character-level language modeling.
- **When to avoid:** Very long sequences (use LSTM/GRU), tasks requiring long-range memory.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Handles variable-length sequences | Vanishing/exploding gradient problem |
| Parameter sharing across time | Struggles with long-term dependencies (> 10–20 steps) |
| Fewer parameters than feedforward for same capacity | Sequential computation — slow to train |
| Natural for time series data | Sensitive to sequence length scaling |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Forward (per step) | O(h² + h·i + h·o) | O(h) |
| BPTT (per sequence) | O(T · (h² + h·i + h·o)) | O(T · h) |
| Training (per epoch) | O(n · T · h²) | O(T · h) |

where T = sequence length, h = hidden size, i = input size, o = output size.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `hidden_size` | Dimension of hidden state (memory capacity) | 16–128 for most problems. Larger → more capacity but slower. |
| `learning_rate` | Step size for gradient descent | 0.001–0.01. Vanilla RNNs need careful tuning. |
| `n_iter` | Number of training epochs | Increase until loss plateaus. |

## 9. Implementation Notes
- Uses tanh activation for hidden state (outputs in [-1,1]), which helps keep gradients bounded compared to sigmoid.
- BPTT unfolds the computation graph over the full sequence and accumulates gradients at each time step.
- Hidden state is carried forward but re-initialized to zero for each new sequence (not a stateful RNN).
- Gradient clipping is not implemented but would help prevent exploding gradients — a common addition for vanilla RNNs.
- The forward pass computes outputs at every time step (many-to-many). For many-to-one tasks, only the last output is used.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Test MSE:  0.006176
  Final training loss: 0.006737
  First 5 predictions: [0.8156 0.9354 0.935  0.8683 0.7044]
  First 5 true values: [0.8824 0.9846 0.9904 0.8993 0.7201]
```

## 11. Interview Q&A

**Q1: What is the vanishing gradient problem in RNNs?**
> During BPTT, gradients are multiplied by W_hh at each time step. If the eigenvalues of W_hh are < 1, gradients shrink exponentially with sequence length, preventing the network from learning long-range dependencies.

**Q2: What is the difference between many-to-one and many-to-many RNN architectures?**
> Many-to-one: produces a single output after processing the entire sequence (e.g., sentiment classification). Many-to-many: produces an output at every time step (e.g., language modeling, this implementation).

**Q3: Why tanh instead of ReLU for the hidden state?**
> tanh outputs are bounded in (-1, 1), which helps keep hidden state values from exploding. ReLU's unbounded output can cause the hidden state to grow rapidly through the recurrence, leading to instability.

**Q4: What is BPTT and how is it different from standard backpropagation?**
> BPTT unfolds the RNN through time, treating each time step as a layer in a deep network. The gradients are accumulated across all time steps. Standard backpropagation doesn't have the temporal dimension.

**Q5: How do you handle variable-length sequences?**
> Pad shorter sequences to match the longest in the batch (with masking to ignore padded positions), or truncate longer sequences. This implementation assumes fixed-length sequences.

## 12. Further Reading
- Rumelhart, Hinton & Williams (1986). "Learning representations by back-propagating errors"
- Elman, J. (1990). "Finding structure in time" — origin of simple recurrent networks
- Pascanu, R. et al. (2013). "On the difficulty of training Recurrent Neural Networks"
- Goodfellow, Bengio & Courville. "Deep Learning" — Chapter 10 (Sequence Modeling)
