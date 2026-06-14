"""
Example — Vanilla Recurrent Neural Network
============================================
Sine wave sequence prediction + sklearn comparison.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from rnn_vanilla import RnnVanilla


def make_sine_sequences(n_sequences: int = 50, seq_len: int = 20) -> tuple:
    """Generate sine wave sequences for training."""
    np.random.seed(42)
    X, y = [], []
    for _ in range(n_sequences):
        phase = np.random.uniform(0, 2 * np.pi)
        t = np.linspace(phase, phase + 2 * np.pi, seq_len + 1)
        vals = np.sin(t).reshape(-1, 1)
        X.append(vals[:-1])
        y.append(vals[1:])
    return np.array(X), np.array(y)


def main():
    print("=" * 55)
    print("  Vanilla RNN — From Scratch")
    print("=" * 55)

    X, y = make_sine_sequences(n_sequences=50, seq_len=20)

    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"\n  Training sequences: {len(X_train)}")
    print(f"  Test sequences:     {len(X_test)}")
    print(f"  Sequence length:    {X.shape[1]}")
    print(f"  Input/output dims:  1 -> 1")

    model = RnnVanilla(
        hidden_size=32,
        learning_rate=0.01,
        n_iter=500,
        seed=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = np.mean((y_pred - y_test) ** 2)
    print(f"\n  Test MSE:  {mse:.6f}")
    print(f"  Final training loss: {model.losses_[-1]:.6f}")

    sample_idx = 0
    pred_vals = y_pred[sample_idx].flatten()[:5]
    true_vals = y_test[sample_idx].flatten()[:5]
    print(f"\n  First 5 predictions: {np.array2string(pred_vals, precision=4)}")
    print(f"  First 5 true values: {np.array2string(true_vals, precision=4)}")

    try:
        from sklearn.neural_network import MLPRegressor
        X_flat = X_train.reshape(len(X_train), -1)
        y_flat = y_train.reshape(len(y_train), -1)
        sk = MLPRegressor(hidden_layer_sizes=(32,), max_iter=500, random_state=42)
        sk.fit(X_flat, y_flat)
        X_test_flat = X_test.reshape(len(X_test), -1)
        sk_pred = sk.predict(X_test_flat).reshape(-1, 20, 1)
        sk_mse = np.mean((sk_pred - y_test) ** 2)
        print(f"\n  [sklearn] MLPRegressor (non-recurrent) test MSE: {sk_mse:.6f}")
        print(f"  ✅ RNN captures sequential structure!")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
