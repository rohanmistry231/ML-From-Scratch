"""
Example — Matrix Factorization (SVD)
=====================================
Demo on a synthetic rating matrix with from-scratch SVD-based MF.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from matrix_factorization import MatrixFactorization


def main():
    print("=" * 55)
    print("  Matrix Factorization (SVD) — From Scratch")
    print("=" * 55)

    np.random.seed(42)

    # ── Synthetic rating matrix ──────────────────────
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
    print(f"  Sparsity: {np.sum(R > 0) / R.size:.1%} known")

    # ── Train matrix factorization ───────────────────
    mf = MatrixFactorization(n_factors=3, learning_rate=0.01, reg=0.1,
                             n_epochs=200, random_state=42)
    mf.fit(R)
    full_preds = mf.predict()

    print(f"\n  Predicted rating matrix (n_factors=3):")
    print(np.round(full_preds, 2))

    # Check reconstruction on known ratings
    known_mask = R > 0
    mse_known = np.mean((R[known_mask] - full_preds[known_mask]) ** 2)
    print(f"\n  Reconstruction MSE (known ratings): {mse_known:.4f}")

    # Predict a specific missing rating
    pred = mf.predict(np.array([[0, 2]]))[0]
    print(f"  Predicted rating for user 0, item 2: {pred:.2f}")

    # ── Effect of latent dimension ───────────────────
    print(f"\n{'─' * 55}")
    print("  Effect of n_factors on reconstruction")
    print(f"{'─' * 55}")

    for nf in [2, 5, 10, 20]:
        mf_tmp = MatrixFactorization(n_factors=nf, learning_rate=0.01,
                                     reg=0.1, n_epochs=200, random_state=42)
        mf_tmp.fit(R)
        preds_tmp = mf_tmp.predict()
        mse = np.mean((R[known_mask] - preds_tmp[known_mask]) ** 2)
        print(f"  n_factors={nf:2d}  |  Known MSE: {mse:.4f}")

    # ── Compare with surprise SVD ────────────────────
    try:
        from surprise import Dataset, Reader, SVD as SurpriseSVD
        from surprise.model_selection import train_test_split as surprise_split
        import warnings; warnings.filterwarnings('ignore')

        print(f"\n{'─' * 55}")
        print("  Comparison with surprise SVD")
        print(f"{'─' * 55}")

        rows, cols = np.where(R > 0)
        ratings = R[rows, cols]
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(
            np.array([(u, i, r) for u, i, r in zip(rows, cols, ratings)], dtype=object),
            reader
        )
        trainset, testset = surprise_split(data, test_size=0.25, random_state=42)

        svd = SurpriseSVD(n_factors=3, random_state=42)
        svd.fit(trainset)
        preds_surprise = svd.test(testset)
        rmse_surprise = np.sqrt(np.mean(
            [float(p.est - p.r_ui) ** 2 for p in preds_surprise]
        ))
        print(f"  surprise SVD RMSE: {rmse_surprise:.4f}")

        our_preds = []
        our_true = []
        for p in preds_surprise:
            our_p = mf.predict(np.array([[p.uid, p.iid]]))[0]
            our_preds.append(our_p)
            our_true.append(p.r_ui)
        our_rmse = np.sqrt(np.mean((np.array(our_true) - np.array(our_preds)) ** 2))
        print(f"  Our MF RMSE:       {our_rmse:.4f}")

    except ImportError:
        print("\n  (surprise not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
