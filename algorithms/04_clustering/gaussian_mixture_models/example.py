"""
Example — Gaussian Mixture Models (EM)
============================================================
Demo on synthetic blobs + comparison with scikit-learn.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from gaussian_mixture_models import GaussianMixtureModels


def main():
    print("=" * 55)
    print("  Gaussian Mixture Models (EM) — From Scratch")
    print("=" * 55)

    # ── Generate synthetic data ──────────────────────
    np.random.seed(42)
    n_samples = 300

    # Three overlapping blobs with different shapes
    X = np.vstack([
        np.random.randn(100, 2) * 0.5 + [0, 0],
        np.random.randn(100, 2) * 0.8 + [3, 2],
        np.random.randn(100, 2) * 0.3 + [1, 5],
    ])
    true_labels = np.repeat([0, 1, 2], 100)

    # ── Fit from-scratch model ───────────────────────
    model = GaussianMixtureModels(n_components=3, random_state=42)
    labels = model.fit_predict(X)

    print(f"\n  Number of components: {model.n_components}")
    print(f"  Converged in {model.n_iter_} iterations")
    print(f"  Log-likelihood:      {model.log_likelihood_:.2f}")
    print(f"  Means:\n{model.means_}")
    print(f"  Weights: {model.weights_}")

    # ── Compare with scikit-learn ────────────────────
    try:
        from sklearn.mixture import GaussianMixture as SklearnGMM
        from sklearn.metrics import adjusted_rand_score

        sk_model = SklearnGMM(n_components=3, random_state=42, reg_covar=1e-6)
        sk_labels = sk_model.fit_predict(X)

        ari = adjusted_rand_score(true_labels, labels)
        sk_ari = adjusted_rand_score(true_labels, sk_labels)

        print(f"\n  [from-scratch]  ARI: {ari:.4f}")
        print(f"  [sklearn]       ARI: {sk_ari:.4f}")

        if abs(ari - sk_ari) < 0.15:
            print("  ✅ GMM matches sklearn!")
        else:
            print(f"  ⚠️  ARI differs (probabilistic models can vary)")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
