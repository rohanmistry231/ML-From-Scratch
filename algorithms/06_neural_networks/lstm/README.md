# Long Short-Term Memory (LSTM)

> **Category:** Neural Networks — Sequence Modeling

---

## 1. One-Line Summary
An LSTM is a recurrent neural network with gating mechanisms (forget, input, output) that control information flow, allowing it to learn long-range dependencies that vanilla RNNs fail to capture.

## 2. Intuition
Think of the LSTM's cell state as a conveyor belt running through the network. Gates are like workers along the belt that decide what to keep, what to add, and what to pass forward:

- **Forget gate** decides what old information to discard ("forget the irrelevant context").
- **Input gate** decides what new information to store ("remember this important detail").
- **Output gate** decides what information to reveal as the hidden state ("use this for the current output").

This gating mechanism is like a smart to-do list: you cross out completed items (forget), add new tasks (input), and decide what to work on now (output).

## 3. The Math

**Forget gate:** $$f_t = \sigma(W_{xf} x_t + W_{hf} h_{t-1} + b_f)$$

**Input gate:** $$i_t = \sigma(W_{xi} x_t + W_{hi} h_{t-1} + b_i)$$

**Candidate cell:** $$\tilde{c}_t = \tanh(W_{xc} x_t + W_{hc} h_{t-1} + b_c)$$

**Cell state update:** $$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

**Output gate:** $$o_t = \sigma(W_{xo} x_t + W_{ho} h_{t-1} + b_o)$$

**Hidden state:** $$h_t = o_t \odot \tanh(c_t)$$

| Symbol | Meaning |
|--------|---------|
| f_t | Forget gate (0 = forget all, 1 = keep all) |
| i_t | Input gate (how much new info to add) |
| o_t | Output gate (what to expose) |
| c_t | Cell state (long-term memory) |
| Ĉ_t | Candidate cell state |
| h_t | Hidden state (short-term / output) |
| ⊙ | Element-wise multiplication |
| σ | Sigmoid (gate values in [0, 1]) |

## 4. Pseudocode
```
function forward(x_seq):
    h, c = zeros, zeros
    For t = 1 to T:
        f = sigmoid(x_t @ W_xf + h @ W_hf + b_f)
        i = sigmoid(x_t @ W_xi + h @ W_hi + b_i)
        o = sigmoid(x_t @ W_xo + h @ W_ho + b_o)
        c_tilde = tanh(x_t @ W_xc + h @ W_hc + b_c)
        c = f * c + i * c_tilde
        h = o * tanh(c)
        y_t = h @ W_hy + b_y
    Return cache, outputs

function fit(X, y):
    Initialize all gate weights
    For each epoch:
        For each sequence:
            Forward → cache
            BPTT through all gates → update weights
```

## 5. Assumptions & When to Use
- **Long-range dependencies** in sequence data.
- **When to use:** Language modeling, machine translation, speech recognition, time series with long patterns, music generation.
- **When to avoid:** Short sequences (vanilla RNN suffices), non-sequential data, real-time applications with tight latency.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Solves vanishing gradient for long sequences | 4× more parameters than vanilla RNN |
| Learns long-range dependencies (100+ steps) | Slower training and inference |
| Gating provides interpretable control | Can overfit on small datasets |
| State-of-the-art for many sequence tasks | GRU is a simpler alternative |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Forward (per step) | O(4(h² + h·i)) | O(h) |
| BPTT (per sequence) | O(T · 4(h² + h·i + h·o)) | O(T · h) |
| Training (per epoch) | O(n · T · h²) | O(T · h) |

where T = sequence length, h = hidden size, i = input size.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `hidden_size` | Dimension of cell/hidden state | 32–256. Larger → more memory capacity. |
| `learning_rate` | Step size for gradient descent | 0.001–0.01 typical for LSTMs. |
| `n_iter` | Number of training epochs | Watch for loss plateau. |

## 9. Implementation Notes
- All four gates (forget, input, output, candidate) are computed as separate matrix multiplies for clarity. In practice they could be fused into a single 4×-sized matrix multiply for efficiency.
- The forget bias is initialized to zero; many implementations set it to 1.0 to bias the forget gate toward remembering at initialization.
- The cell state c_t is the key innovation: the additive update (f_t ⊙ c_{t-1} + i_t ⊙ Ĉ_t) allows gradients to flow unchanged through time when the forget gate is open, solving the vanishing gradient problem.
- BPTT computes gradients separately for each of the 4 gates and accumulates them across all time steps.
- Uses MSE loss for regression; could use cross-entropy for classification with a softmax output.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Test MSE:  0.007072
  Final training loss: 0.006200
  First 5 predictions: [-0.3175 -0.6267 -0.8138 -0.8907 -0.8789]
  First 5 true values: [-0.5709 -0.7967 -0.9445 -0.9998 -0.9572]
```

## 11. Interview Q&A

**Q1: How does the LSTM solve the vanishing gradient problem?**
> The cell state has an additive update (c_t = f_t ⊙ c_{t-1} + i_t ⊙ Ĉ_t) rather than multiplicative. When the forget gate is close to 1, the gradient can flow backward through the cell state without shrinking, even over hundreds of steps.

**Q2: What is the purpose of each of the three gates?**
> Forget gate: decides what to discard from the cell state. Input gate: decides what new information to store. Output gate: decides what parts of the cell state to output as the hidden state.

**Q3: How many parameters does an LSTM have compared to a vanilla RNN?**
> An LSTM has 4× the weight matrices of a vanilla RNN (forget, input, output, candidate gates vs. one hidden state update). This means roughly 4× the parameters for the same hidden size.

**Q4: What is peephole connection in LSTMs?**
> Peephole connections allow the gates to also see the cell state c_t, not just the hidden state h_t. This gives the gates direct access to the cell's memory. Many modern implementations omit peepholes for simplicity.

**Q5: What is the difference between LSTM and GRU?**
> GRU (Gated Recurrent Unit) combines the forget and input gates into a single "update gate" and merges the cell state with the hidden state. GRU has 3 gates instead of 4, fewer parameters, and often performs similarly to LSTM on many tasks.

## 12. Further Reading
- Hochreiter & Schmidhuber (1997). "Long Short-Term Memory" — the original paper
- Gers, Schmidhuber & Cummins (2000). "Learning to Forget: Continual Prediction with LSTM"
- Graves, A. (2012). "Supervised Sequence Labelling with Recurrent Neural Networks"
- Colah's blog: "Understanding LSTMs" — https://colah.github.io/posts/2015-08-Understanding-LSTMs/
