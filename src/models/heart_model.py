"""
heart_model.py
--------------
A lightweight neural-network classifier for heart disease prediction,
implemented with NumPy only (no deep-learning framework needed).

Architecture
------------
Input(13) → Dense(32, ReLU) → Dropout(0.3) → Dense(16, ReLU) → Dense(1, Sigmoid)

Why NumPy-only?
  • No external DL framework installation required
  • Parameters are plain numpy arrays → trivially serialisable for FedAvg
  • Still expressive enough for tabular data
"""

import numpy as np


# ── Activation functions ──────────────────────────────────────────────────────

def relu(z):
    return np.maximum(0, z)


def relu_grad(z):
    return (z > 0).astype(np.float32)


def sigmoid(z):
    # Numerically stable sigmoid
    return np.where(z >= 0,
                    1 / (1 + np.exp(-z)),
                    np.exp(z) / (1 + np.exp(z)))


# ── Binary cross-entropy ──────────────────────────────────────────────────────

def bce_loss(y_true, y_pred, eps=1e-9):
    y_pred = np.clip(y_pred, eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


# ── Neural Network ────────────────────────────────────────────────────────────

class HeartDiseaseNet:
    """
    Two-hidden-layer neural network for binary classification.

    Parameters
    ----------
    input_dim  : number of input features (depends on selected dataset schema)
    hidden1    : neurons in first hidden layer  (default 32)
    hidden2    : neurons in second hidden layer (default 16)
    lr         : learning rate                  (default 0.01)
    dropout    : dropout rate during training   (default 0.3)
    """

    def __init__(self, input_dim=13, hidden1=32, hidden2=16,
                 lr=0.01, dropout=0.3, random_state=42):
        np.random.seed(random_state)
        self.lr = lr
        self.dropout = dropout

        # He initialisation — better for ReLU activations
        scale1 = np.sqrt(2.0 / input_dim)
        scale2 = np.sqrt(2.0 / hidden1)
        scale3 = np.sqrt(2.0 / hidden2)

        self.params = {
            "W1": np.random.randn(input_dim, hidden1).astype(np.float32) * scale1,
            "b1": np.zeros((1, hidden1), dtype=np.float32),
            "W2": np.random.randn(hidden1, hidden2).astype(np.float32) * scale2,
            "b2": np.zeros((1, hidden2), dtype=np.float32),
            "W3": np.random.randn(hidden2, 1).astype(np.float32) * scale3,
            "b3": np.zeros((1, 1), dtype=np.float32),
        }
        # Adam optimiser moment estimates
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0   # time step for Adam bias correction

    # ── Forward pass ─────────────────────────────────────────────────────────

    def forward(self, X, training=False):
        """
        Returns final probability AND cache dict for backprop.
        Dropout is only applied when training=True.
        """
        p = self.params
        cache = {}

        # Layer 1
        cache["Z1"] = X @ p["W1"] + p["b1"]
        cache["A1"] = relu(cache["Z1"])
        if training and self.dropout > 0:
            mask1 = (np.random.rand(*cache["A1"].shape) > self.dropout).astype(np.float32)
            cache["A1"] *= mask1
            cache["mask1"] = mask1

        # Layer 2
        cache["Z2"] = cache["A1"] @ p["W2"] + p["b2"]
        cache["A2"] = relu(cache["Z2"])
        if training and self.dropout > 0:
            mask2 = (np.random.rand(*cache["A2"].shape) > self.dropout).astype(np.float32)
            cache["A2"] *= mask2
            cache["mask2"] = mask2

        # Output layer
        cache["Z3"] = cache["A2"] @ p["W3"] + p["b3"]
        cache["A3"] = sigmoid(cache["Z3"])

        cache["X"] = X
        return cache["A3"], cache

    # ── Backward pass ─────────────────────────────────────────────────────────

    def backward(self, y_true, cache):
        """
        Computes gradients via backprop and updates params with Adam.
        """
        p = self.params
        n = y_true.shape[0]
        y = y_true.reshape(-1, 1)

        # Output gradient
        dZ3 = cache["A3"] - y                           # (n, 1)
        grads = {
            "W3": cache["A2"].T @ dZ3 / n,
            "b3": dZ3.mean(axis=0, keepdims=True),
        }

        dA2 = dZ3 @ p["W3"].T
        if "mask2" in cache:
            dA2 *= cache["mask2"]
        dZ2 = dA2 * relu_grad(cache["Z2"])
        grads["W2"] = cache["A1"].T @ dZ2 / n
        grads["b2"] = dZ2.mean(axis=0, keepdims=True)

        dA1 = dZ2 @ p["W2"].T
        if "mask1" in cache:
            dA1 *= cache["mask1"]
        dZ1 = dA1 * relu_grad(cache["Z1"])
        grads["W1"] = cache["X"].T @ dZ1 / n
        grads["b1"] = dZ1.mean(axis=0, keepdims=True)

        # Adam update
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self.t += 1
        for k in p:
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * grads[k]
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * grads[k] ** 2
            m_hat = self.m[k] / (1 - beta1 ** self.t)
            v_hat = self.v[k] / (1 - beta2 ** self.t)
            p[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(self, X, y, epochs=10, batch_size=32, verbose=False):
        """
        Mini-batch SGD (Adam) training loop.

        Returns
        -------
        history : list of per-epoch loss values
        """
        n = len(X)
        history = []
        for epoch in range(1, epochs + 1):
            # Shuffle
            idx = np.random.permutation(n)
            X_s, y_s = X[idx], y[idx]

            epoch_losses = []
            for start in range(0, n, batch_size):
                Xb = X_s[start:start + batch_size]
                yb = y_s[start:start + batch_size]
                preds, cache = self.forward(Xb, training=True)
                loss = bce_loss(yb.reshape(-1, 1), preds)
                epoch_losses.append(loss)
                self.backward(yb, cache)

            avg_loss = np.mean(epoch_losses)
            history.append(float(avg_loss))
            if verbose:
                print(f"  Epoch {epoch:3d}/{epochs} — loss: {avg_loss:.4f}")

        return history

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_proba(self, X):
        probs, _ = self.forward(X, training=False)
        return probs.ravel()

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    # ── Parameter serialisation (needed for FedAvg) ───────────────────────────

    def get_weights(self):
        """Returns a flat list of parameter arrays (copies)."""
        return [v.copy() for v in self.params.values()]

    def set_weights(self, weights):
        """Sets parameters from a list of arrays."""
        for key, val in zip(self.params.keys(), weights):
            self.params[key] = val.copy()

    def get_param_shapes(self):
        return [(k, v.shape) for k, v in self.params.items()]
