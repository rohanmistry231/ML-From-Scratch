# Gaussian Mixture Models (EM)

> **Category:** Unsupervised Learning — Clustering

---

## 1. One-Line Summary
Gaussian Mixture Models represent the data as a weighted sum of K Gaussian distributions, using the Expectation-Maximization (EM) algorithm to iteratively estimate their parameters (means, covariances, mixing weights).

## 2. Intuition
Instead of hard-assigning each point to a cluster (like K-Means), GMM says "this point has a 70% chance of belonging to cluster A and 30% to cluster B." Each cluster is an ellipse (Gaussian) with its own center, shape, and orientation.

EM alternates between:
- **E-step:** Estimate how much each point "belongs" to each cluster (responsibilities).
- **M-step:** Update the Gaussians to best fit the weighted points.

## 3. The Math

**Model:** $p(x) = \sum_{k=1}^{K} \pi_k \, \mathcal{N}(x | \mu_k, \Sigma_k)$

**E-step (responsibilities):**

$$\gamma_{ik} = \frac{\pi_k \, \mathcal{N}(x_i | \mu_k, \Sigma_k)}{\sum_{j=1}^{K} \pi_j \, \mathcal{N}(x_i | \mu_j, \Sigma_j)}$$

**M-step (parameter updates):**

$$n_k = \sum_{i=1}^{n} \gamma_{ik}$$

$$\pi_k = \frac{n_k}{n}$$

$$\mu_k = \frac{1}{n_k} \sum_{i=1}^{n} \gamma_{ik} x_i$$

$$\Sigma_k = \frac{1}{n_k} \sum_{i=1}^{n} \gamma_{ik} (x_i - \mu_k)(x_i - \mu_k)^T$$

| Symbol | Meaning |
|--------|---------|
| K | Number of components |
| π_k | Mixing coefficient for component k |
| μ_k | Mean of component k |
| Σ_k | Covariance of component k |
| γ_{ik} | Responsibility of component k for point i |

## 4. Pseudocode
```
function GMM(X, K):
    1. Initialize μ_k, Σ_k, π_k
    2. Repeat until convergence:
        // E-step
        For each point i and component k:
            Compute responsibility γ_ik
        // M-step
        Update π_k, μ_k, Σ_k using weighted MLE
    3. Return labels: argmax of responsibilities
```

## 5. Assumptions & When to Use
- **Data is generated from a mixture of Gaussians** (each cluster is normally distributed).
- **Good for:** overlapping clusters, elliptical clusters, soft assignments (probabilities), density estimation.
- **Bad for:** non-Gaussian clusters, high-dimensional data (covariance estimation is expensive), very large datasets.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Soft clustering (probabilistic assignments) | Assumes Gaussian distributions |
| Captures elliptical clusters of different shapes/sizes | Sensitive to initialization |
| Can model overlapping clusters | Can converge to local optima |
| Generates density estimate for the data | Many parameters to estimate (O(K·d²)) |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| E-step (per iteration) | O(n · K · d²) | O(n · K) for responsibilities |
| M-step (per iteration) | O(n · K · d²) — covariance estimation | O(K · d²) for covariances |
| Total | O(I · n · K · d²) | O(n · K + K · d²) |

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `n_components` | Number of Gaussian components | AIC, BIC, silhouette score |
| `covariance_type` | "full", "diag", or "spherical" | full = most flexible, spherical = fastest |
| `tol` | Log-likelihood convergence threshold | Smaller = more iterations |
| `max_iter` | Maximum EM iterations | Increase if needed |

## 9. Implementation Notes
- The covariance matrix is regularized (small diagonal addition) to ensure positive-definiteness.
- Cholesky decomposition is used for numerically stable log-likelihood computation.
- Hard labels are assigned by taking argmax over responsibilities after convergence.
- `predict_proba()` is provided for soft clustering outputs.

## 10. How to Run
```bash
python example.py
```

## 11. Interview Q&A

**Q1: What is the difference between GMM and K-Means?**
> K-Means hard-assigns points to clusters; GMM gives soft probabilities. K-Means assumes spherical clusters; GMM captures elliptical shapes. GMM is more flexible but slower.

**Q2: What happens if the covariance matrix becomes singular?**
> The likelihood goes to infinity, breaking EM. Regularization (adding εI) prevents this. This is sklearn's `reg_covar` parameter.

**Q3: How do you choose the number of components?**
> Use information criteria: AIC (Akaike) or BIC (Bayesian). Lower is better. Both trade off likelihood vs. model complexity.

**Q4: Why is EM used instead of direct maximum likelihood?**
> The log-likelihood of a GMM is not convex and has no closed-form solution. EM provides an iterative procedure that monotonically increases likelihood.

**Q5: What does it mean that EM is guaranteed to converge?**
> EM always increases the log-likelihood (or leaves it unchanged) at each iteration. It converges to a local optimum (not necessarily global).

## 12. Further Reading
- Dempster, Laird, & Rubin (1977). "Maximum likelihood from incomplete data via the EM algorithm"
- Bishop, C. "Pattern Recognition and Machine Learning" — Chapter 9
- Wikipedia: Expectation–maximization algorithm — https://en.wikipedia.org/wiki/Expectation%E2%80%93maximization_algorithm
