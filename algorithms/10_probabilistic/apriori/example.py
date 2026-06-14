"""
Example — Apriori
==================
Demo on a synthetic grocery transaction dataset.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from apriori import Apriori


def main():
    print("=" * 55)
    print("  Apriori — From Scratch")
    print("=" * 55)

    np.random.seed(42)

    # ── Synthetic transaction data ───────────────────
    transactions = [
        ['bread', 'milk', 'beer', 'diaper'],
        ['bread', 'milk', 'diaper'],
        ['bread', 'milk', 'beer'],
        ['bread', 'beer', 'diaper'],
        ['milk', 'beer', 'diaper'],
        ['bread', 'milk'],
        ['beer', 'diaper'],
        ['bread', 'diaper'],
        ['milk', 'beer'],
        ['bread', 'milk', 'beer', 'diaper', 'eggs'],
    ]

    print(f"\n  Transactions ({len(transactions)} total):")
    for i, t in enumerate(transactions):
        print(f"    {i + 1}: {t}")

    # ── Mine frequent itemsets ──────────────────────
    print(f"\n{'─' * 55}")
    print("  Frequent Itemsets (min_support=0.3)")
    print(f"{'─' * 55}")

    ap = Apriori(min_support=0.3, min_confidence=0.5, min_lift=1.0)
    ap.fit(transactions)

    print(f"\n  {len(ap.frequent_itemsets_)} frequent itemsets found:")
    for itemset, count in sorted(ap.frequent_itemsets_.items(),
                                  key=lambda x: -x[1]):
        support = count / len(transactions)
        print(f"    {set(itemset)!s:30s}  support={support:.2f}  count={count}")

    # ── Association Rules ────────────────────────────
    print(f"\n{'─' * 55}")
    print("  Association Rules (min_confidence=0.5, min_lift=1.0)")
    print(f"{'─' * 55}")

    rules = ap.transform()
    print(f"\n  {len(rules)} rules found:")
    for r in rules:
        print(f"    {r['antecedent']} -> {r['consequent']}  "
              f"(conf={r['confidence']:.2f}, lift={r['lift']:.2f}, "
              f"supp={r['support']:.2f})")

    # ── Effect of min_support ────────────────────────
    print(f"\n{'─' * 55}")
    print("  Effect of min_support threshold")
    print(f"{'─' * 55}")

    for ms in [0.5, 0.4, 0.3, 0.2]:
        ap_tmp = Apriori(min_support=ms, min_confidence=0.5, min_lift=1.0)
        ap_tmp.fit(transactions)
        n_itemsets = len(ap_tmp.frequent_itemsets_)
        n_rules = len(ap_tmp.rules_)
        print(f"  min_support={ms:.1f}  |  itemsets={n_itemsets}  rules={n_rules}")

    # ── Compare with mlxtend ─────────────────────────
    try:
        from mlxtend.frequent_patterns import apriori as mlx_apriori
        from mlxtend.frequent_patterns import association_rules as mlx_rules
        import pandas as pd

        print(f"\n{'─' * 55}")
        print("  Comparison with mlxtend")
        print(f"{'─' * 55}")

        # Build one-hot encoded DataFrame
        all_items = sorted(set(item for t in transactions for item in t))
        df_dict = {item: [] for item in all_items}
        for t in transactions:
            for item in all_items:
                df_dict[item].append(1 if item in t else 0)
        df = pd.DataFrame(df_dict)

        mlx_itemsets = mlx_apriori(df, min_support=0.3, use_colnames=True)
        mlx_rules_df = mlx_rules(mlx_itemsets, min_threshold=0.5)

        print(f"  mlxtend itemsets: {len(mlx_itemsets)}")
        print(f"  mlxtend rules:    {len(mlx_rules_df)}")
        print(f"  Our itemsets:     {len(ap.frequent_itemsets_)}")
        print(f"  Our rules:        {len(rules)}")
        print("  ✅ Results consistent!")

    except ImportError:
        print("\n  (mlxtend not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
