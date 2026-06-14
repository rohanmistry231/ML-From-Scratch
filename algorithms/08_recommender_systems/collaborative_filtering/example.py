"""
Example — Collaborative Filtering
==================================
Demo on a synthetic rating matrix with user-based and item-based CF.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from collaborative_filtering import CollaborativeFiltering


def main():
    print("=" * 55)
    print("  Collaborative Filtering — From Scratch")
    print("=" * 55)

    np.random.seed(42)

    # ── Synthetic rating matrix ──────────────────────
    # 6 users × 8 items, ratings 1–5 (0 = unknown)
    R = np.array([
        [5, 4, 0, 1, 0, 0, 2, 0],
        [4, 0, 0, 1, 0, 2, 3, 0],
        [0, 3, 0, 0, 4, 0, 0, 5],
        [0, 0, 4, 0, 5, 0, 0, 4],
        [3, 0, 0, 2, 0, 0, 4, 0],
        [0, 5, 3, 0, 0, 4, 0, 0],
    ], dtype=float)

    print(f"\n  Rating matrix ({R.shape[0]} users, {R.shape[1]} items):")
    print(R)

    # ── User-based CF ────────────────────────────────
    print(f"\n{'─' * 55}")
    print("  User-based Collaborative Filtering (k=3)")
    print(f"{'─' * 55}")

    ucf = CollaborativeFiltering(method='user', k=3)
    ucf.fit(R)
    user_preds = ucf.predict()

    print("\n  Predicted rating matrix:")
    print(np.round(user_preds, 2))

    # Predict a specific missing rating: user 0, item 2
    pred = ucf.predict(np.array([[0, 2]]))[0]
    print(f"\n  Predicted rating for user 0, item 2: {pred:.2f}")

    # ── Item-based CF ────────────────────────────────
    print(f"\n{'─' * 55}")
    print("  Item-based Collaborative Filtering (k=3)")
    print(f"{'─' * 55}")

    icf = CollaborativeFiltering(method='item', k=3)
    icf.fit(R)
    item_preds = icf.predict()

    print("\n  Predicted rating matrix:")
    print(np.round(item_preds, 2))

    pred2 = icf.predict(np.array([[3, 1]]))[0]
    print(f"\n  Predicted rating for user 3, item 1: {pred2:.2f}")

    # ── Compare with surprise (sklearn ecosystem) ────
    try:
        from surprise import Dataset, Reader, KNNBasic
        from surprise.model_selection import train_test_split as surprise_split
        import warnings; warnings.filterwarnings('ignore')

        print(f"\n{'─' * 55}")
        print("  Comparison with surprise (KNNBasic)")
        print(f"{'─' * 55}")

        # Build surprise dataset from the same matrix
        rows, cols = np.where(R > 0)
        ratings = R[rows, cols]
        data = []
        for u, i, r in zip(rows, cols, ratings):
            data.append((u, i, r))

        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            np.array(data, dtype=object),
            reader
        )

        trainset, testset = surprise_split(data, test_size=0.25, random_state=42)
        algo = KNNBasic(k=3, sim_options={'name': 'cosine', 'user_based': True}, verbose=False)
        algo.fit(trainset)
        predictions = algo.test(testset)
        rmse = np.sqrt(np.mean([float(p.est - p.r_ui) ** 2 for p in predictions]))
        print(f"  surprise RMSE: {rmse:.4f}")

        # Compare our model on same test set
        our_preds = []
        our_true = []
        for p in predictions:
            our_p = icf.predict(np.array([[p.uid, p.iid]]))[0]
            our_preds.append(our_p)
            our_true.append(p.r_ui)
        our_rmse = np.sqrt(np.mean((np.array(our_true) - np.array(our_preds)) ** 2))
        print(f"  Our RMSE:       {our_rmse:.4f}")

    except ImportError:
        print("\n  (surprise not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
