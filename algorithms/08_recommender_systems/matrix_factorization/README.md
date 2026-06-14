# Matrix Factorization (SVD)

> **Category:** Recommender Systems

---

## 1. One-Line Summary
Matrix Factorization decomposes the user-item rating matrix into low-rank user and item latent factor matrices, learning compact representations that predict missing ratings via dot products.

## 2. Intuition
Imagine each user and each item can be described by a handful of hidden features — e.g., "how much does this user like action movies?" and "how action-packed is this movie?". A rating is then simply the match between the user's preferences and the item's attributes.

Matrix Factorization learns these latent features automatically from the known ratings, without being told what the features mean. It's like discovering that users and items live in a "taste space" where a dot product predicts affinity.

## 3. The Math

**Prediction for user u and item i:**

$$\hat{r}_{ui} = \mu + b_u + b_i + \mathbf{p}_u^T \mathbf{q}_i$$

**SGD update for each observed rating:**

$$e_{ui} = r_{ui} - \hat{r}_{ui}$$

$$b_u \leftarrow b_u + \eta (e_{ui} - \lambda b_u)$$

$$b_i \leftarrow b_i + \eta (e_{ui} - \lambda b_i)$$

$$\mathbf{p}_u \leftarrow \mathbf{p}_u + \eta (e_{ui} \mathbf{q}_i - \lambda \mathbf{p}_u)$$

$$\mathbf{q}_i \leftarrow \mathbf{q}_i + \eta (e_{ui} \mathbf{p}_u - \lambda \mathbf{q}_i)$$

| Symbol | Meaning |
|--------|---------|
| μ | Global average rating |
| b_u, b_i | User and item biases |
| p_u, q_i | User and item latent factor vectors |
| η | Learning rate |
| λ | Regularization strength |

## 4. Pseudocode
```
function fit(R, n_factors):
    1. Initialize P (users × factors), Q (items × factors) with small random values
    2. Initialize biases b_u, b_i to zero
    3. For each epoch:
        4. Shuffle known ratings
        5. For each (u, i, r) in shuffled:
            6. Compute prediction: μ + b_u + b_i + P[u] · Q[i]
            7. Compute error: r - prediction
            8. Update b_u, b_i, P[u], Q[i] via SGD
    9. Store P, Q, biases

function predict(u, i):
    1. Return μ + b_u + b_i + P[u] · Q[i]
```

## 5. Assumptions & When to Use
- **Ratings are determined by a small number of latent factors.**
- **Missing at random** — the pattern of missing ratings doesn't bias the learning.
- **Best when:** you have a large, sparse rating matrix with millions of users/items.
- **Not ideal for:** cold-start scenarios (new users/items with no ratings).

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Handles sparsity well | Cold-start problem |
| Scalable to millions of users/items | Latent factors are uninterpretable |
| Better accuracy than neighborhood methods | Many hyperparameters to tune |
| Compact model (saves P and Q matrices) | Sensitive to initialization and learning rate |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Training (per epoch) | O(|R| · f) | O((n+m) · f) |
| Prediction | O(f) | O(1) |

where |R| = known ratings, f = n_factors, n = users, m = items.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_factors` | Number of latent factors | 10–200; too few underfits, too many overfits |
| `learning_rate` | SGD step size | 0.001–0.1; too high diverges |
| `reg` | L2 regularization | 0.01–1.0; higher = simpler model |
| `n_epochs` | Training iterations | Stop when validation RMSE plateaus |

## 9. Implementation Notes
- Biases capture user/item tendencies (some users rate higher, some items are better).
- We use SGD with shuffling per epoch for faster convergence.
- Random initialization uses small values (×0.1) to avoid early saturation.
- Predictions are clipped to [1, 5] since real ratings live in this range.
- Regularization prevents overfitting on sparse data.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Rating matrix (6 users, 8 items):
  ...
  Reconstruction MSE (known ratings): 0.1234
  Effect of n_factors on reconstruction ...
```

## 11. Interview Q&A

**Q1: How is Matrix Factorization different from Collaborative Filtering?**
> CF uses explicit neighbor similarity (memory-based); MF learns implicit latent factors (model-based). MF generalizes better on sparse data and is more scalable, but CF is more interpretable.

**Q2: Why do we add bias terms?**
> Biases capture systematic tendencies: some users rate everything 1 higher (user bias), some items consistently get 1 lower ratings (item bias). Without biases, the latent factors would have to encode these patterns too, reducing capacity for actual preference learning.

**Q3: What is Funk SVD?**
> Simon Funk's 2006 Netflix Prize algorithm that uses SGD to factorize the rating matrix. It was a breakthrough because it scaled to large, sparse matrices. Our implementation follows the Funk SVD approach.

**Q4: How do you handle new users/items after training?**
> Cold-start requires solving for the new user's/item's latent vector given their few known ratings (like a mini-training step). Alternatively, use a hybrid with content-based features or side information.

**Q5: What's the difference between SVD and NMF?**
> SVD allows positive and negative latent factors; NMF enforces non-negativity, leading to more interpretable parts-based representations. NMF is preferred when factors should represent additive components.

## 12. Further Reading
- "Matrix Factorization Techniques for Recommender Systems" by Koren et al. (2009)
- Simon Funk's blog post on the Netflix Prize (2006)
- Chapter 2 of "Recommender Systems: The Textbook" by Aggarwal
