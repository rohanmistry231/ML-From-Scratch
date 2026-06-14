# Apriori

> **Category:** Probabilistic Models / Association Rule Mining

---

## 1. One-Line Summary
Apriori is an algorithm for mining frequent itemsets and generating association rules using the downward-closure property (if an itemset is infrequent, all its supersets are also infrequent).

## 2. Intuition
A supermarket wants to know which products are bought together. The Apriori algorithm systematically explores combinations of items, using the key insight that if "bread" alone is rarely bought, then "bread + caviar" is even less likely to be frequent.

This "apriori" (prior) knowledge lets the algorithm prune the search space dramatically — instead of checking all 2^n possible itemsets, it only grows candidates that have a chance of being frequent.

## 3. The Math

**Support of itemset X:**

$$\text{support}(X) = \frac{\text{count}(X)}{N}$$

**Confidence of rule X → Y:**

$$\text{confidence}(X \rightarrow Y) = \frac{\text{support}(X \cup Y)}{\text{support}(X)}$$

**Lift of rule X → Y:**

$$\text{lift}(X \rightarrow Y) = \frac{\text{support}(X \cup Y)}{\text{support}(X) \cdot \text{support}(Y)}$$

**Downward-closure (Apriori) property:**

$$\text{if } X \text{ is infrequent, then } \forall Z \supset X, Z \text{ is infrequent}$$

| Symbol | Meaning |
|--------|---------|
| N | Total number of transactions |
| support(X) | Fraction of transactions containing X |
| confidence | Conditional probability P(Y | X) |
| lift | How much more likely Y is given X (>1 = positive correlation) |

## 4. Pseudocode
```
L₁ = {frequent 1-itemsets}
For k = 2 while L_{k-1} ≠ ∅:
    C_k = candidates generated from L_{k-1} (join + prune)
    For each transaction t:
        Count support for all candidates in C_k that are subsets of t
    L_k = {c ∈ C_k | support(c) ≥ min_support}
All frequent itemsets = ∪ L_k

For each frequent itemset I:
    For each non-empty proper subset A ⊂ I:
        B = I \ A
        confidence = support(I) / support(A)
        lift = confidence / support(B)
        If confidence ≥ min_confidence and lift ≥ min_lift:
            Output rule A → B
```

## 5. Assumptions & When to Use
- **Binary transaction data** — each item is either present or absent in a transaction.
- **Items are treated symmetrically** — no ordering or hierarchy.
- **Best when:** the number of items is moderate and you want all association rules.
- **Not ideal for:** very dense datasets (many frequent items → huge candidate sets) or datasets with long transactions.

## 6. Pros & Cons
| Pros | Cons |
|------|------|
| Easy to understand and implement | Can be slow on dense data (many candidates) |
| Complete — finds all frequent itemsets | Multiple database scans |
| Pruning via downward-closure is efficient | Min-support threshold is critical |
| Output is interpretable rules | Many redundant rules at low thresholds |

## 7. Time & Space Complexity
| Operation | Time | Space |
|-----------|------|-------|
| Candidate generation | O(|L_{k-1}|²) per level | O(|C_k|) |
| Support counting | O(N · |C_k|) per pass | O(|L_k|) |
| Total | O(N · 2^m) worst-case | O(|L|) |

where N = transactions, m = items, |L| = frequent itemsets. In practice, pruning makes it much faster.

## 8. Hyperparameters
| Parameter | What It Does | How to Tune |
|-----------|-------------|-------------|
| `min_support` | Minimum fraction of transactions containing an itemset | 0.01–0.5; lower = more itemsets |
| `min_confidence` | Minimum confidence for rules | 0.5–0.9; higher = fewer, stronger rules |
| `min_lift` | Minimum lift for rules | 1.0–3.0; > 1 means positive correlation |

## 9. Implementation Notes
- We use integer encoding of items for efficient subset checking.
- Candidate generation uses the join step: two (k-1)-itemsets are joined if their first k-2 items are identical.
- The prune step removes candidates with infrequent (k-1)-subsets.
- Support counting iterates over all transactions and checks candidate subset membership.
- Rules are sorted by lift descending.
- The `transform` method returns the list of discovered rules (API consistency).

## 10. How to Run
```bash
python example.py
```
**Expected output:**
```
  Frequent Itemsets (min_support=0.3):
    {'bread'}          support=0.70
    {'milk'}           support=0.70
    {'beer', 'diaper'} support=0.60
  Association Rules:
    ['beer'] -> ['diaper']  (conf=0.75, lift=1.25)
```

## 11. Interview Q&A

**Q1: What is the Apriori property and how does it help?**
> The Apriori (downward-closure) property states: if an itemset is infrequent, all its supersets are also infrequent. This lets us prune the candidate space: we only generate candidates from frequent (k-1)-itemsets, dramatically reducing computation.

**Q2: What's the difference between support, confidence, and lift?**
> Support measures how common an itemset/rule is. Confidence measures how reliable the rule is (conditional probability). Lift measures how much better the rule is than random chance. Lift > 1 means positive correlation; lift < 1 means negative correlation.

**Q3: What are the limitations of the Apriori algorithm?**
> (1) Multiple database scans (one per k). (2) Candidate generation can be expensive for dense datasets. (3) Min-support is a single threshold — rare but valuable itemsets are discarded. (4) Many redundant rules at low thresholds.

**Q4: How is FP-Growth better than Apriori?**
> FP-Growth uses a compressed tree structure (FP-tree) to mine frequent itemsets without explicit candidate generation. It requires only two database scans and is typically much faster than Apriori, especially for dense datasets.

**Q5: What metrics would you use to evaluate association rules beyond confidence/lift?**
> Conviction (dependency strength), leverage (difference from independence), chi-squared test (statistical significance), and Kulczynski (imbalance measure) — especially useful for imbalanced data.

## 12. Further Reading
- "Fast Algorithms for Mining Association Rules" by Agrawal & Srikant (1994) — original Apriori paper
- Chapter 6 of "Data Mining: Concepts and Techniques" by Han, Kamber & Pei
- Wikipedia: Association Rule Learning — https://en.wikipedia.org/wiki/Association_rule_learning
