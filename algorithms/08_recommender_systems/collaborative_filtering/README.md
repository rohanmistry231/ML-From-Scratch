# Collaborative Filtering

> **Category:** Recommender Systems

---

## 1. One-Line Summary
Collaborative Filtering recommends items by finding similar users (user-based) or similar items (item-based) based on past rating patterns, using the weighted average of neighbors' ratings.

## 2. Intuition
**User-based CF:** "People like you also liked..." — if Alice and Bob have rated movies similarly in the past, recommend to Alice the movies that Bob liked and she hasn't seen.

**Item-based CF:** "Customers who bought this also bought..." — if users tend to rate items X and Y similarly, then recommend Y to someone who liked X.

Think of it as your friends making recommendations based on their taste, scaled by how similar their taste is to yours.

## 3. The Math

**Mean-centered cosine similarity between users a and b:**

$$\text{sim}(a, b) = \frac{\sum_{i \in I_{ab}} (r_{ai} - \bar{r}_a)(r_{bi} - \bar{r}_b)}{\sqrt{\sum_{i \in I_{ab}} (r_{ai} - \bar{r}_a)^2} \sqrt{\sum_{i \in I_{ab}} (r_{bi} - \bar{r}_b)^2}}$$

**User-based prediction for user u on item i:**

$$\hat{r}_{ui} = \bar{r}_u + \frac{\sum_{v \in N_k(u)} \text{sim}(u, v) \cdot (r_{vi} - \bar{r}_v)}{\sum_{v \in N_k(u)} |\text{sim}(u, v)|}$$

| Symbol | Meaning |
|--------|---------|
| r_{ui} | Rating of user u for item i |
| \bar{r}_u | Mean rating of user u |
| I_{ab} | Items rated by both users a and b |
| N_k(u) | k nearest neighbors of user u |

## 4. Pseudocode
```
function fit(R):
    1. Compute mean rating for each user and item
    2. For each pair of users/items:
        3. Find commonly rated items/users
        4. Compute mean-centered cosine similarity
    5. Store similarity matrix

function predict(u, i):
    1. Find all users (items) who rated item i (rated by user u)
    2. Compute similarity weights between target and neighbors
    3. Select k nearest neighbors
    4. Return weighted average of neighbors' deviations
```

## 5. Assumptions & When to Use
- **Users/items with similar past behavior will agree in the future.**
- **Rating scales are consistent** (mean-centering helps with bias).
- **Cold-start problem:** new users/items with no ratings cannot be recommended.
- **Best when:** you have a dense enough rating matrix with sufficient overlap.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Intuitive and interpretable | Cold-start problem |
| No content/metadata needed | Sparsity hurts coverage |
| Works well in practice | Scales poorly with users/items (O(n²)) |
| Easy to explain recommendations | Popularity bias |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| User-sim matrix | O(n² · m) | O(n²) |
| Item-sim matrix | O(m² · n) | O(m²) |
| Prediction (per pair) | O(k) | O(1) |

where n = users, m = items, k = neighbors.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `method` | 'user' or 'item' based CF | Try both; item-based often works better for stable item sets |
| `k` | Number of neighbors | Cross-validate 5–50; larger k smooths more |
| `min_similarity` | Minimum similarity threshold | Filter out weak correlations (0.1–0.3) |

## 9. Implementation Notes
- We use mean-centered cosine similarity to correct for user/item rating bias (some users rate everything 4+; some are strict).
- Only the top-k most similar neighbors are used for prediction, which improves speed and reduces noise.
- Predictions are clipped to the valid rating range [1, 5].
- Both user-based and item-based variants are implemented with a shared interface.

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Rating matrix (6 users, 8 items):
[[5. 4. 0. 1. 0. 0. 2. 0.]
 ...
  User-based CF predictions:
[[4.95 4.03 3.12 1.05 ...]
  ...
  Item-based CF predictions consistent with user-based.
```

## 11. Interview Q&A

**Q1: What's the difference between user-based and item-based CF?**
> User-based finds similar users to the target user; item-based finds similar items to the target item. Item-based is often preferred in practice because items are more stable than users (item similarities change less over time), and it's more interpretable ("people who bought X also bought Y").

**Q2: How do you handle the cold-start problem?**
> New users/items with zero ratings cannot be handled by CF alone. Solutions include: asking for initial ratings (onboarding), using content-based features, or hybrid approaches with popularity-based fallback.

**Q3: What similarity metrics can be used besides cosine?**
> Pearson correlation (equivalent to mean-centered cosine), Euclidean distance, Jaccard similarity (for binary data), and adjusted cosine (subtracts item mean for item-based CF).

**Q4: What is the sparsity problem?**
> In most real-world datasets, users rate only a tiny fraction of items (>99% sparsity). This makes it hard to find common ratings between users/items, reducing coverage and reliability of similarity estimates.

**Q5: How do you evaluate a recommender system?**
> Offline: RMSE/MAE on held-out ratings, precision@k, recall@k, NDCG. Online: A/B testing with click-through rates, conversion rates, user engagement.

## 12. Further Reading
- Chapter 9 of "Recommender Systems Handbook" by Ricci et al.
- "Item-Based Collaborative Filtering Recommendation Algorithms" by Sarwar et al. (2001)
- Wikipedia: Collaborative Filtering — https://en.wikipedia.org/wiki/Collaborative_filtering
