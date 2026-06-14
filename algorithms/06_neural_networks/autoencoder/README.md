# Autoencoder

> **Category:** Neural Networks — Unsupervised Representation Learning

---

## 1. One-Line Summary
An autoencoder is an unsupervised neural network that learns to compress input data into a lower-dimensional latent space and then reconstruct it back, capturing the most important features in the process.

## 2. Intuition
Imagine you're writing a summary of a long book. You compress the key information into a few pages (encoding), and later someone should be able to reconstruct the full story from your summary (decoding). The better your summary, the more accurate the reconstruction.

The autoencoder works the same way: it learns to squeeze high-dimensional data through a narrow bottleneck (the encoder), and the decoder learns to reconstruct the original from that compressed representation. The network is forced to find the most informative features.

## 3. The Math

**Encoder (compression):**

$$h = f_e(x) = g(W_e x + b_e)$$

**Latent code (bottleneck):**

$$z = h_{\text{latent}}$$

**Decoder (reconstruction):**

$$\hat{x} = f_d(z) = \sigma(W_d z + b_d)$$

**Reconstruction loss (MSE):**

$$J = \frac{1}{n} \sum_{i=1}^{n} (x_i - \hat{x}_i)^2$$

| Symbol | Meaning |
|--------|---------|
| x | Original input |
| h | Encoder hidden representation |
| z | Latent code (bottleneck) |
| x̂ | Reconstructed output |
| f_e | Encoder function |
| f_d | Decoder function |
| W_e, b_e | Encoder weights and biases |
| W_d, b_d | Decoder weights and biases |
| g | Non-linear activation (ReLU/sigmoid) |
| σ | Sigmoid activation for output |

## 4. Pseudocode
```
function forward(X):
    # Encoder
    h = X
    For each encoder layer:
        h = activation(W · h + b)
    latent = h

    # Decoder
    h = latent
    For each decoder layer:
        h = activation(W · h + b)
    reconstruction = sigmoid(output)
    Return activations, latent, reconstruction

function fit(X):
    Initialize encoder + decoder weights
    For each epoch:
        activations, latent, reconstruction = forward(X)
        loss = MSE(X, reconstruction)
        Backward pass → update all weights
        Record loss

function transform(X):
    Return encoder(X)  → latent code

function reconstruct(X):
    Return forward(X)  → reconstruction
```

## 5. Assumptions & When to Use
- **The data lies on a lower-dimensional manifold** within the high-dimensional space.
- **When to use:** Dimensionality reduction, anomaly detection (high reconstruction error = anomaly), denoising, feature learning, data compression.
- **When to avoid:** When interpretability of individual latent dimensions is needed (use PCA), very small datasets, when simple linear methods suffice.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Learns non-linear embeddings | Can overfit (simply memorize inputs) |
| Unsupervised — no labels needed | Training can be unstable |
| Many variants (denoising, VAE, sparse) | Latent space may not be continuous |
| Works for dimensionality reduction | Less interpretable than PCA |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Forward pass | O(n · (d·h₁ + h₁·h₂ + ...)) | O(d + latent_dim) |
| Backward pass | O(n · (d·h₁ + h₁·h₂ + ...)) | O(Σ(layer_i·layer_{i+1})) |
| Training (per epoch) | O(n · Σ(layer_i·layer_{i+1})) | O(Σ l_i) |

where d = input dimension, layer_i = neurons at layer i.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `encoding_dim` | Bottleneck / latent dimension | Start at 2–10 for visualization. Higher → more capacity. |
| `hidden_dims` | Encoder hidden layer sizes | (32, 16) for small data, larger for complex data. |
| `learning_rate` | Step size for gradient descent | 0.001–0.01 typical. |
| `n_iter` | Number of training epochs | Increase until loss plateaus. |
| `activation` | Hidden layer activation | ReLU for deeper encoders, sigmoid for shallower. |

## 9. Implementation Notes
- The encoder and decoder are symmetric: decoder mirrors encoder's hidden layers in reverse order.
- Output layer uses sigmoid (bounds output to [0,1]). For unbounded data, use linear output.
- The loss is MSE between input and reconstruction — the network learns identity through a bottleneck.
- Gradient computation treats encoder and decoder separately during backpropagation, with the latent layer acting as the bridge.
- The `transform()` method exposes just the encoder for dimensionality reduction; `reconstruct()` runs the full forward pass.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Train reconstruction MSE: 0.366170
  Test reconstruction MSE:  0.462454
  Final training loss:      0.366253
  Latent code shape: (400, 2)
  Latent mean:       [ 0.2170999  -0.35558135]
  Latent std:        [1.21056155 1.43138414]
```

## 11. Interview Q&A

**Q1: What is the difference between an autoencoder and PCA?**
> PCA learns a linear transformation (orthogonal projection) that preserves maximum variance. Autoencoders learn a non-linear transformation via neural networks, allowing them to capture more complex manifolds. PCA is a special case of a linear autoencoder.

**Q2: What is the risk of an autoencoder with a bottleneck that is too wide?**
> If the latent dimension is close to or equal to the input dimension, the autoencoder can learn the identity function (just copy input to output) without learning meaningful representations. The bottleneck forces compression.

**Q3: What is a denoising autoencoder?**
> A variant where the input is corrupted with noise, and the autoencoder must reconstruct the clean original. This forces the network to learn robust features rather than simply memorizing the input.

**Q4: How do you detect anomalies with an autoencoder?**
> Train on normal data only. For anomalous samples, the reconstruction error will be high because the network hasn't learned to compress abnormal patterns. Set a threshold on reconstruction MSE.

**Q5: What is the difference between an autoencoder and a variational autoencoder (VAE)?**
> A standard autoencoder learns a deterministic latent code. A VAE learns a probability distribution over the latent space (mean and variance), enabling generative sampling — you can interpolate in latent space and generate new, realistic data.

## 12. Further Reading
- Rumelhart, Hinton & Williams (1986). "Learning representations by back-propagating errors" — early autoencoder ideas
- Hinton & Salakhutdinov (2006). "Reducing the Dimensionality of Data with Neural Networks" — deep autoencoder breakthrough
- Goodfellow, Bengio & Courville. "Deep Learning" — Chapter 14 (Autoencoders)
- Kingma & Welling (2013). "Auto-Encoding Variational Bayes" (VAE paper)
