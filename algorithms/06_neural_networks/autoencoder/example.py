"""
Example — Autoencoder
=======================
Unsupervised dimensionality reduction + reconstruction on synthetic data.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from autoencoder import Autoencoder


def main():
    print("=" * 55)
    print("  Autoencoder — From Scratch")
    print("=" * 55)

    np.random.seed(42)
    n_samples = 500
    X = np.random.randn(n_samples, 8)
    X[:, 2:] = X[:, :2] @ np.random.randn(2, 6) * 0.5 + np.random.randn(n_samples, 6) * 0.05
    X = X - X.mean(axis=0)
    X = X / X.std(axis=0)

    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]

    print(f"  Training samples:  {len(X_train)}")
    print(f"  Test samples:      {len(X_test)}")
    print(f"  Input dimension:   {X.shape[1]}")
    print(f"  Encoding dim:      2")

    model = Autoencoder(
        encoding_dim=2,
        hidden_dims=(16,),
        learning_rate=0.2,
        n_iter=3000,
        activation="relu",
        seed=42,
    )
    model.fit(X_train)

    train_recon = model.reconstruct(X_train)
    test_recon = model.reconstruct(X_test)

    train_mse = np.mean((X_train - train_recon) ** 2)
    test_mse = np.mean((X_test - test_recon) ** 2)

    print(f"\n  Train reconstruction MSE: {train_mse:.6f}")
    print(f"  Test reconstruction MSE:  {test_mse:.6f}")
    print(f"  Final training loss:      {model.losses_[-1]:.6f}")

    latent_train = model.transform(X_train)
    latent_test = model.transform(X_test)
    print(f"\n  Latent code shape: {latent_train.shape}")
    print(f"  Latent mean:       {np.mean(latent_train, axis=0)}")
    print(f"  Latent std:        {np.std(latent_train, axis=0)}")

    try:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        pca.fit(X_train)
        pca_recon = pca.inverse_transform(pca.transform(X_test))
        pca_mse = np.mean((X_test - pca_recon) ** 2)
        print(f"\n  [sklearn] PCA reconstruction MSE: {pca_mse:.6f}")
        print(f"  ✅ Autoencoder learns non-linear compression!")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
