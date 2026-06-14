"""
Apriori — From Scratch
========================
Apriori algorithm for frequent itemset mining and association rule learning.

Finds frequent itemsets using the downward-closure property and
generates association rules with confidence and lift metrics.

Pure Python + NumPy implementation. No ML libraries.
"""

import numpy as np
from itertools import combinations
from collections import defaultdict


class Apriori:
    """
    Apriori algorithm for association rule mining.

    Parameters
    ----------
    min_support : float, default=0.5
        Minimum support threshold (fraction of transactions).
    min_confidence : float, default=0.7
        Minimum confidence for generated rules.
    min_lift : float, default=1.0
        Minimum lift for generated rules.

    Attributes
    ----------
    frequent_itemsets_ : dict
        Dictionary mapping frozenset -> support count.
    rules_ : list of dict
        Generated association rules with antecedent, consequent,
        support, confidence, and lift.
    """

    def __init__(self, min_support: float = 0.5, min_confidence: float = 0.7,
                 min_lift: float = 1.0):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.min_lift = min_lift
        self.frequent_itemsets_ = {}
        self.rules_ = []
        self._transactions = []
        self._n_transactions = 0

    def fit(self, transactions: list) -> "Apriori":
        """
        Mine frequent itemsets from a list of transactions.

        Parameters
        ----------
        transactions : list of list
            Each transaction is a list of items (strings or ints).

        Returns
        -------
        self
        """
        self._transactions = [list(set(t)) for t in transactions]
        self._n_transactions = len(self._transactions)

        # Map items to integer indices for efficiency
        all_items = sorted(set(item for t in self._transactions for item in t))
        self._item_to_idx = {item: i for i, item in enumerate(all_items)}
        self._idx_to_item = {i: item for item, i in self._item_to_idx.items()}
        self._n_items = len(all_items)

        # Convert transactions to integer sets
        self._transactions_idx = [
            set(self._item_to_idx[item] for item in t)
            for t in self._transactions
        ]

        self._min_support_count = int(np.ceil(self.min_support * self._n_transactions))

        # Build frequent itemsets of size 1
        self.frequent_itemsets_ = {}
        item_counts = defaultdict(int)
        for t in self._transactions_idx:
            for item in t:
                item_counts[item] += 1

        for item, count in item_counts.items():
            if count >= self._min_support_count:
                self.frequent_itemsets_[frozenset([self._idx_to_item[item]])] = count

        # Iteratively build larger itemsets
        k = 2
        while True:
            candidates = self._generate_candidates(
                [set(fs) for fs in self.frequent_itemsets_.keys() if len(fs) == k - 1],
                k
            )
            if not candidates:
                break

            new_itemsets = {}
            for candidate in candidates:
                count = self._count_support(candidate)
                if count >= self._min_support_count:
                    itemset = frozenset(self._idx_to_item[i] for i in candidate)
                    new_itemsets[itemset] = count

            if not new_itemsets:
                break

            self.frequent_itemsets_.update(new_itemsets)
            k += 1

        # Generate association rules
        self._generate_rules()

        return self

    def _generate_candidates(self, prev_itemsets: list, k: int) -> list:
        """
        Generate candidate itemsets of size k from frequent (k-1)-itemsets
        using the Apriori join step.
        """
        candidates = []
        n = len(prev_itemsets)
        for i in range(n):
            for j in range(i + 1, n):
                # Join if first k-2 items are the same
                a_list = sorted(prev_itemsets[i])
                b_list = sorted(prev_itemsets[j])
                if a_list[:k - 2] == b_list[:k - 2]:
                    candidate = prev_itemsets[i] | prev_itemsets[j]
                    if len(candidate) == k:
                        # Prune: check all (k-1)-subsets are frequent
                        if self._has_frequent_subsets(candidate, prev_itemsets):
                            candidates.append(candidate)
        return candidates

    def _has_frequent_subsets(self, candidate: set, prev_itemsets: list) -> bool:
        """Check if all (k-1)-subsets of candidate are frequent."""
        for subset in combinations(candidate, len(candidate) - 1):
            if set(subset) not in prev_itemsets:
                return False
        return True

    def _count_support(self, itemset: set) -> int:
        """Count how many transactions contain the itemset."""
        count = 0
        for t in self._transactions_idx:
            if itemset.issubset(t):
                count += 1
        return count

    def _generate_rules(self):
        """Generate association rules from frequent itemsets."""
        self.rules_ = []

        for itemset, support_count in self.frequent_itemsets_.items():
            if len(itemset) < 2:
                continue

            itemset_support = support_count / self._n_transactions
            itemset_idx = set(self._item_to_idx[item] for item in itemset)

            # Generate all non-empty proper subsets
            item_list = list(itemset)
            for r in range(1, len(item_list)):
                for antecedent in combinations(item_list, r):
                    antecedent_set = set(antecedent)
                    consequent_set = itemset - antecedent_set
                    if not consequent_set:
                        continue

                    ant_idx = set(self._item_to_idx[item] for item in antecedent_set)
                    ant_count = sum(
                        1 for t in self._transactions_idx if ant_idx.issubset(t)
                    )

                    if ant_count == 0:
                        continue

                    confidence = support_count / ant_count
                    if confidence < self.min_confidence:
                        continue

                    antecedent_items = sorted(antecedent_set)
                    consequent_items = sorted(consequent_set)

                    # Lift: P(A & C) / (P(A) * P(C))
                    cons_idx = set(self._item_to_idx[item] for item in consequent_set)
                    cons_count = sum(
                        1 for t in self._transactions_idx if cons_idx.issubset(t)
                    )
                    lift = itemset_support / (
                        (ant_count / self._n_transactions)
                        * (cons_count / self._n_transactions) + 1e-16
                    )

                    if lift < self.min_lift:
                        continue

                    self.rules_.append({
                        'antecedent': antecedent_items,
                        'consequent': consequent_items,
                        'support': itemset_support,
                        'confidence': confidence,
                        'lift': lift,
                    })

        # Sort by lift descending
        self.rules_.sort(key=lambda r: -r['lift'])

    def transform(self, transactions: list = None) -> list:
        """
        Return discovered frequent itemsets and rules.

        Parameters
        ----------
        transactions : list, optional
            Not used; included for API consistency.

        Returns
        -------
        list of association rules.
        """
        return self.rules_
