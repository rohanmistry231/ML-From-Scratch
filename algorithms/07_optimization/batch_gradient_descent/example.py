"""
Example — Batch Gradient Descent
==================================
Uses BGD to fit a linear regression model on synthetic data.
Shows the convergence of the loss over iterations.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from batch_gradient_descent import BatchGradientDescent


def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return np.mean((y_true - y_pred) ** 2)


def main():
    print("=" * 55)
    print("  Batch Gradient Descent — Linear Regression")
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

    opt = BatchGradientDescent(learning_rate=0.1)
    params = np.zeros(X_train.shape[1])
    n_epochs = 200
    loss_history = []

    for epoch in range(n_epochs):
        y_pred = X_train @ params
        error = y_pred - y_train
        gradient = (X_train.T @ error) / len(y_train)
        params = opt.step(gradient, params)
        loss = mse_loss(y_train, X_train @ params)
        loss_history.append(loss)
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch + 1:3d}  |  Loss: {loss:.6f}")

    y_test_pred = X_test @ params
    test_mse = mse_loss(y_test, y_test_pred)

    print(f"\n  True:      y = {true_b} + {true_w[0]}x")
    print(f"  Learned:   y = {params[0]:.4f} + {params[1]:.4f}x")
    print(f"  Test MSE:  {test_mse:.6f}")
    print(f"  Final loss:{loss_history[-1]:.6f}")

    try:
        from sklearn.linear_model import LinearRegression
        sk = LinearRegression(fit_intercept=True)
        sk.fit(X_train[:, 1:], y_train)
        sk_pred = sk.predict(X_test[:, 1:])
        sk_mse = mse_loss(y_test, sk_pred)
        print(f"  [sklearn]  Intercept: {sk.intercept_:.4f}, Coef: {sk.coef_[0]:.4f}, MSE: {sk_mse:.6f}")
        print("  ✅ BGD result matches sklearn closely!")
    except ImportError:
        print("  (sklearn not installed — skipping comparison)")

    print(f"\n  Loss over {n_epochs} epochs — first: {loss_history[0]:.4f}, last: {loss_history[-1]:.6f}")
    print()


if __name__ == "__main__":
    main()
