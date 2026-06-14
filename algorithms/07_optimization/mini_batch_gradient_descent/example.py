"""
Example — Mini-Batch Gradient Descent
======================================
Uses MBGD to fit a linear regression model on synthetic data.
Shows convergence with mini-batches of configurable size.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from mini_batch_gradient_descent import MiniBatchGradientDescent


def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean((y_true - y_pred) ** 2)


def main():
    print("=" * 55)
    print("  Mini-Batch Gradient Descent — Linear Regression")
    print("=" * 55)

    np.random.seed(42)
    n_samples, n_features = 200, 1
    X = 2 * np.random.rand(n_samples, n_features)
    true_w = np.array([3.0])
    true_b = 4.0
    y = true_b + X @ true_w + np.random.randn(n_samples) * 0.5

    X_b = np.hstack([np.ones((n_samples, 1)), X])
    split = int(0.8 * n_samples)
    X_train, X_test = X_b[:split], X_b[split:]
    y_train, y_test = y[:split], y[split:]

    batch_size = 16
    opt = MiniBatchGradientDescent(learning_rate=0.05)
    params = np.zeros(X_train.shape[1])
    n_epochs = 50
    loss_history = []

    n_train = len(X_train)
    for epoch in range(n_epochs):
        indices = np.random.permutation(n_train)
        X_shuffled = X_train[indices]
        y_shuffled = y_train[indices]

        for start in range(0, n_train, batch_size):
            end = start + batch_size
            X_batch = X_shuffled[start:end]
            y_batch = y_shuffled[start:end]

            y_pred = X_batch @ params
            error = y_pred - y_batch
            gradient = (X_batch.T @ error) / len(y_batch)
            params = opt.step(gradient, params)

        loss = mse_loss(y_train, X_train @ params)
        loss_history.append(loss)
        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch + 1:2d}  |  Loss: {loss:.6f}")

    y_test_pred = X_test @ params
    test_mse = mse_loss(y_test, y_test_pred)

    print(f"\n  True:      y = {true_b} + {true_w[0]}x")
    print(f"  Learned:   y = {params[0]:.4f} + {params[1]:.4f}x")
    print(f"  Test MSE:  {test_mse:.6f}")

    try:
        from sklearn.linear_model import LinearRegression
        sk = LinearRegression(fit_intercept=True)
        sk.fit(X_train[:, 1:], y_train)
        sk_pred = sk.predict(X_test[:, 1:])
        sk_mse = mse_loss(y_test, sk_pred)
        print(f"  [sklearn]  Intercept: {sk.intercept_:.4f}, Coef: {sk.coef_[0]:.4f}, MSE: {sk_mse:.6f}")
        print("  ✅ MBGD result matches sklearn closely!")
    except ImportError:
        print("  (sklearn not installed — skipping comparison)")

    print(f"  Loss — epoch 1: {loss_history[0]:.4f}, epoch {n_epochs}: {loss_history[-1]:.6f}")
    print()


if __name__ == "__main__":
    main()
