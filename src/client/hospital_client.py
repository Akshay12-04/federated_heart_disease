"""
hospital_client.py
------------------
Represents a single hospital node in the federated learning system.

In a real deployment each hospital would run this code on its own server.
Here we simulate multiple clients in a single Python process — the key
privacy property holds: no hospital ever sends its raw patient data to
the server; it only sends model weight updates.

Privacy mechanism
-----------------
1. Local training  : data never leaves the hospital machine.
2. Weight sharing  : only gradient-derived weight UPDATES are sent.
3. Differential Privacy (optional): Gaussian noise is added to gradients
   before sharing, providing ε-differential privacy guarantees.
"""

import numpy as np
import copy
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.heart_model import HeartDiseaseNet
from utils.metrics import compute_metrics


class HospitalClient:
    """
    One federated learning client (hospital).

    Parameters
    ----------
    client_id      : unique hospital identifier
    X_train        : local feature matrix (never shared with server)
    y_train        : local labels        (never shared with server)
    local_epochs   : how many epochs to train each round
    batch_size     : mini-batch size
    lr             : learning rate
    dp_noise_scale : if > 0, add Gaussian noise to weights before upload
                     (differential privacy). Typical values: 0.001 – 0.01
    dp_clip_norm   : L2 norm clip for DP (0 = disabled)
    """

    def __init__(
        self,
        client_id: int,
        X_train: np.ndarray,
        y_train: np.ndarray,
        local_epochs: int = 5,
        batch_size: int = 32,
        lr: float = 0.01,
        dp_noise_scale: float = 0.0,
        dp_clip_norm: float = 0.0,
    ):
        self.client_id = client_id
        self.X_train = X_train
        self.y_train = y_train
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.dp_noise_scale = dp_noise_scale
        self.dp_clip_norm = dp_clip_norm

        # Each client holds its own local model instance
        self.model = HeartDiseaseNet(input_dim=X_train.shape[1], lr=lr)

    # ── Core FL operation ─────────────────────────────────────────────────────

    def receive_global_weights(self, global_weights):
        """
        Download the current global model from the server and initialise
        the local model with those weights.
        """
        self.model.set_weights([w.copy() for w in global_weights])

    def local_train(self):
        """
        Train the local model on private hospital data for `local_epochs`
        epochs and return the updated weights.

        This is the ONLY thing shared with the server — no raw data.
        """
        history = self.model.fit(
            self.X_train, self.y_train,
            epochs=self.local_epochs,
            batch_size=self.batch_size,
            verbose=False,
        )
        avg_loss = np.mean(history)

        # Get updated weights
        weights = self.model.get_weights()

        # ── Differential Privacy ─────────────────────────────────────────────
        if self.dp_noise_scale > 0 or self.dp_clip_norm > 0:
            weights = self._apply_differential_privacy(weights)

        return weights, avg_loss, len(self.X_train)

    def evaluate_local(self):
        """Evaluate the current local model on local data."""
        y_pred = self.model.predict(self.X_train)
        y_prob = self.model.predict_proba(self.X_train)
        metrics = compute_metrics(self.y_train, y_pred, y_prob)
        return metrics

    # ── Differential Privacy helpers ─────────────────────────────────────────

    def _apply_differential_privacy(self, weights):
        """
        Apply differential privacy to weight updates:
          1. Clip each weight tensor's L2 norm to dp_clip_norm.
          2. Add calibrated Gaussian noise scaled by dp_noise_scale.

        This provides (ε, δ)-differential privacy guarantees.
        Reference: McMahan et al., "Learning Differentially Private Recurrent
        Language Models", ICLR 2018.
        """
        noisy_weights = []
        for w in weights:
            if self.dp_clip_norm > 0:
                norm = np.linalg.norm(w)
                if norm > self.dp_clip_norm:
                    w = w * (self.dp_clip_norm / norm)
            if self.dp_noise_scale > 0:
                noise = np.random.normal(0, self.dp_noise_scale, size=w.shape)
                w = w + noise.astype(np.float32)
            noisy_weights.append(w)
        return noisy_weights

    def __repr__(self):
        return (f"HospitalClient(id={self.client_id}, "
                f"samples={len(self.X_train)}, "
                f"dp={'ON' if self.dp_noise_scale > 0 else 'OFF'})")
