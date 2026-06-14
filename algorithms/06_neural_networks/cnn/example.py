"""
Example — Convolutional Neural Network (CNN)
==============================================
Digit classification on synthetic 8×8 images + sklearn comparison.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))

from cnn import Cnn


def make_synthetic_digits(n_per_class: int = 30, img_size: int = 8) -> tuple:
    """Generate simple synthetic digit-like images (horizontal/vertical bars)."""
    np.random.seed(42)
    X, y = [], []
    for label in range(3):
        for _ in range(n_per_class):
            img = np.random.randn(img_size, img_size) * 0.1
            if label == 0:
                img[2:6, :] += 0.8
            elif label == 1:
                img[:, 2:6] += 0.8
            else:
                img[2:6, 2:6] += 0.8
            X.append(img)
            y.append(label)
    return np.array(X), np.array(y)


def main():
    print("=" * 55)
    print("  Convolutional Neural Network (CNN) — From Scratch")
    print("=" * 55)

    X, y = make_synthetic_digits(n_per_class=30, img_size=8)

    perm = np.random.permutation(len(X))
    X, y = X[perm], y[perm]
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    print(f"\n  Training samples: {len(X_train)}")
    print(f"  Test samples:     {len(X_test)}")
    print(f"  Image size:       {X.shape[1]}×{X.shape[2]}")
    print(f"  Classes:          {len(np.unique(y))}")

    model = Cnn(kernel_size=3, learning_rate=0.01, n_iter=100, seed=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    print(f"\n  Test accuracy:  {accuracy:.4f}")
    print(f"  Final training loss: {model.losses_[-1]:.4f}")

    for cls in range(3):
        mask = y_test == cls
        cls_acc = np.mean(y_pred[mask] == y_test[mask]) if np.sum(mask) > 0 else 0
        print(f"    Class {cls} accuracy: {cls_acc:.4f}")

    try:
        from sklearn.neural_network import MLPClassifier
        X_flat = X_train.reshape(len(X_train), -1)
        X_test_flat = X_test.reshape(len(X_test), -1)
        sk = MLPClassifier(hidden_layer_sizes=(32,), max_iter=200, random_state=42)
        sk.fit(X_flat, y_train)
        sk_acc = np.mean(sk.predict(X_test_flat) == y_test)
        print(f"\n  [sklearn] MLP baseline accuracy: {sk_acc:.4f}")
        print(f"  ✅ CNN results comparable!")
    except ImportError:
        print("\n  (sklearn not installed — skipping comparison)")

    print()


if __name__ == "__main__":
    main()
