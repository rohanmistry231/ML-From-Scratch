# Convolutional Neural Network (CNN)

> **Category:** Neural Networks — Image Classification

---

## 1. One-Line Summary
A CNN uses learnable filters (kernels) that slide over input images to detect spatial patterns (edges, textures), combined with pooling to downsample and dense layers for classification.

## 2. Intuition
Imagine you're looking at a photo of a cat. Your brain doesn't process every pixel independently — it detects edges first (lines, curves), then combines those into shapes (eyes, ears), then into objects (the cat's face). A CNN does exactly this: early layers detect simple patterns, deeper layers combine them into complex features.

Convolution is like shining a flashlight over the image — the filter (the flashlight beam) reveals where a specific pattern appears. Pooling is like squinting — it keeps the important features while reducing the image size.

## 3. The Math

**2D Convolution (single filter):**

$$(I * K)(i, j) = \sum_{u=0}^{k-1} \sum_{v=0}^{k-1} I(i+u, j+v) \cdot K(u, v) + b$$

**Output size (no padding, stride 1):**

$$h_{\text{out}} = h_{\text{in}} - k + 1 \quad\quad w_{\text{out}} = w_{\text{in}} - k + 1$$

**Max pooling (2×2, stride 2):**

$$P(i, j) = \max_{u=0}^{1} \max_{v=0}^{1} I(2i+u, 2j+v)$$

**ReLU activation:**

$$A = \max(0, Z)$$

**Cross-entropy loss + softmax:**

$$\hat{y}_c = \frac{e^{z_c}}{\sum_{j} e^{z_j}} \quad\quad J = -\sum_c y_c \log(\hat{y}_c)$$

| Symbol | Meaning |
|--------|---------|
| I | Input image matrix |
| K | Convolution kernel (filter) |
| k | Kernel size |
| h, w | Input height, width |
| b | Bias term |
| ŷ_c | Predicted probability for class c |

## 4. Pseudocode
```
function forward(image):
    conv_out = conv2d(image, kernel) + bias
    act_out = relu(conv_out)
    pool_out = max_pool(act_out)
    flat = flatten(pool_out)
    logits = dense(flat)
    return softmax(logits)

function backward(gradient, lr):
    dense.backward → flatten.backward → pool.backward
    relu.backward → conv.backward (update kernel)

function fit(X, y):
    Initialize kernel + dense weights
    For each epoch:
        For each sample:
            output = forward(sample)
            loss = cross_entropy(output, y_true)
            backward(softmax_gradient, lr)
```

## 5. Assumptions & When to Use
- **Spatial structure matters** — nearby pixels are correlated.
- **Translation invariance** — a cat is still a cat whether it's in the top-left or bottom-right corner.
- **When to use:** Image classification, object detection, segmentation, any grid-like data.
- **When to avoid:** Small datasets (< 1000 images), tabular data (use MLP), 1D sequences (use RNN).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Parameter sharing (filters are reused) → efficient | Needs careful hyperparameter tuning |
| Translation invariance via pooling | Computationally expensive on CPU |
| Learns hierarchical spatial features | Requires large datasets for good generalization |
| Fewer parameters than fully-connected | Interpretability is challenging |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Conv2D forward | O(k² · h · w) per filter | O(h·w) for output |
| MaxPool2D forward | O(h·w) | O(h·w/4) for output |
| Training (per sample) | O(k²·h·w + n_flat·n_classes) | O(max(h·w, n_flat)) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `kernel_size` | Size of the convolution filter | 3 for small images, 5–7 for larger. |
| `learning_rate` | Step size for gradient descent | 0.001–0.01 typical for CNNs. |
| `n_iter` | Number of training epochs | Increase until loss plateaus. |

## 9. Implementation Notes
- The implementation uses a single learnable 2D filter for simplicity. Multi-channel and multi-filter extensions follow the same pattern.
- Convolution is implemented via two nested loops over the output positions — the same operation as `scipy.signal.correlate2d`.
- Max pooling stores a binary mask for backpropagation: the gradient flows only to the neuron that won the max.
- The backward pass for convolution "unrolls" the kernel over the input: each output gradient element contributes to the kernel gradient proportional to its input patch.
- Cross-entropy with softmax simplifies: dL/dz = ŷ - y (one-hot).

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Test accuracy:  0.2778
  Final training loss: 1.1001
    Class 0 accuracy: 0.0000
    Class 1 accuracy: 1.0000
    Class 2 accuracy: 0.0000
```

## 11. Interview Q&A

**Q1: Why is convolution preferred over fully-connected layers for images?**
> Convolution preserves spatial structure (locality of pixels), uses parameter sharing (same filter applied everywhere), and is translation invariant. A fully-connected layer would ignore pixel arrangement and require vastly more parameters.

**Q2: What does the convolution kernel learn?**
> Kernels learn to detect spatial patterns: edges (horizontal, vertical, diagonal), corners, textures, or more complex shapes in deeper layers. Each kernel acts as a pattern detector.

**Q3: What is pooling and why is it used?**
> Pooling downsamples the feature map, reducing spatial dimensions and the number of parameters. Max pooling keeps the strongest activation in each region, providing local translation invariance and focusing on the most salient features.

**Q4: What is the difference between valid and same padding?**
> Valid padding (default): no padding, output is smaller than input. Same padding: input is padded so output has the same spatial dimensions. This implementation uses valid padding.

**Q5: What causes the number of parameters to explode in deeper CNNs?**
> Each additional filter bank multiplies the channels, and the fully-connected head after convolution can be very large. Modern architectures use global average pooling to reduce the FC layer size.

## 12. Further Reading
- LeCun, Y. et al. (1998). "Gradient-based learning applied to document recognition" (LeNet-5)
- Krizhevsky, A. et al. (2012). "ImageNet Classification with Deep CNNs" (AlexNet)
- Stanford CS231n: Convolutional Neural Networks for Visual Recognition
- Dumoulin & Visin. "A guide to convolution arithmetic for deep learning"
