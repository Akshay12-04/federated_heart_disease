"""
federated_server.py
-------------------
Central aggregation server for the federated learning system.

Responsibilities
----------------
1. Broadcast the current global model weights to all selected clients.
2. Collect local weight updates from clients after local training.
3. Aggregate updates using FedAvg (weighted average by dataset size).
4. Evaluate the updated global model on a held-out test set.
5. Log and store per-round metrics.

FedAvg Algorithm (McMahan et al., 2017)
----------------------------------------
For each round t:
  global_weights_t+1 = Σ_k (n_k / n_total) * local_weights_k

Where n_k = number of samples in hospital k.
This weighted average ensures hospitals with more patients have
proportionally more influence — mirroring real clinical importance.
"""

import numpy as np
import copy
import time
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.heart_model import HeartDiseaseNet
from utils.metrics import compute_metrics, print_metrics


class FederatedServer:
    """
    Central FL server implementing the FedAvg aggregation strategy.

    Parameters
    ----------
    input_dim        : feature dimensionality (inferred from loaded dataset)
    X_test, y_test   : global hold-out test set for evaluation
    fraction_fit     : fraction of hospitals selected each round (1.0 = all)
    random_state     : reproducibility seed
    """

    def __init__(
        self,
        input_dim: int,
        X_test: np.ndarray,
        y_test: np.ndarray,
        fraction_fit: float = 1.0,
        random_state: int = 42,
    ):
        self.input_dim = input_dim
        self.X_test = X_test
        self.y_test = y_test
        self.fraction_fit = fraction_fit
        self.rng = np.random.default_rng(random_state)

        # Initialise global model
        self.global_model = HeartDiseaseNet(input_dim=input_dim)
        self.global_weights = self.global_model.get_weights()

        # Logging
        self.round_logs = []   # list of dicts, one per FL round

    # ── FedAvg aggregation ────────────────────────────────────────────────────

    def aggregate(self, client_updates):
        """
        FedAvg: weighted average of client weight updates.

        Parameters
        ----------
        client_updates : list of (weights, n_samples) tuples

        Returns
        -------
        aggregated_weights : list of averaged numpy arrays
        """
        total_samples = sum(n for _, n in client_updates)

        # Initialise accumulator with zeros matching the shape of each param
        agg = [np.zeros_like(w) for w in client_updates[0][0]]

        for weights, n_samples in client_updates:
            frac = n_samples / total_samples
            for i, w in enumerate(weights):
                agg[i] += frac * w

        return agg

    # ── Main training loop ────────────────────────────────────────────────────

    def run(self, clients, n_rounds: int = 10):
        """
        Execute the federated training loop.

        Parameters
        ----------
        clients   : list of HospitalClient instances
        n_rounds  : number of communication rounds

        Returns
        -------
        round_logs : list of per-round metric dicts
        """
        print("=" * 65)
        print("  FEDERATED LEARNING - HEART DISEASE PREDICTION")
        print(f"  Hospitals: {len(clients)} | Rounds: {n_rounds} | "
              f"Test samples: {len(self.X_test)}")
        print("=" * 65)

        n_clients = max(1, int(len(clients) * self.fraction_fit))

        for round_num in range(1, n_rounds + 1):
            t0 = time.time()
            print(f"\n{'-'*55}")
            print(f"  ROUND {round_num}/{n_rounds}")
            print(f"{'-'*55}")

            # ── Step 1: Select clients for this round ─────────────────────────
            selected = self.rng.choice(
                len(clients), size=n_clients, replace=False
            )
            selected_clients = [clients[i] for i in selected]
            print(f"  Selected hospitals: "
                  f"{[c.client_id for c in selected_clients]}")

            # ── Step 2: Broadcast global weights ─────────────────────────────
            for client in selected_clients:
                client.receive_global_weights(self.global_weights)

            # ── Step 3: Local training ────────────────────────────────────────
            client_updates = []
            round_losses = []
            for client in selected_clients:
                weights, loss, n_samples = client.local_train()
                client_updates.append((weights, n_samples))
                round_losses.append(loss)
                print(f"    Hospital {client.client_id} "
                      f"({n_samples} samples) - local loss: {loss:.4f}")

            # ── Step 4: FedAvg aggregation ────────────────────────────────────
            self.global_weights = self.aggregate(client_updates)
            self.global_model.set_weights(self.global_weights)

            # ── Step 5: Global evaluation ─────────────────────────────────────
            y_pred = self.global_model.predict(self.X_test)
            y_prob = self.global_model.predict_proba(self.X_test)
            metrics = compute_metrics(self.y_test, y_pred, y_prob)

            elapsed = time.time() - t0
            log = {
                "round": round_num,
                "avg_client_loss": float(np.mean(round_losses)),
                "accuracy":  metrics["accuracy"],
                "precision": metrics["precision"],
                "recall":    metrics["recall"],
                "f1":        metrics["f1"],
                "roc_auc":   metrics.get("roc_auc"),
                "elapsed_s": elapsed,
            }
            self.round_logs.append(log)

            print(f"\n  [Global Model - Round {round_num}]")
            print(f"    Avg Client Loss : {log['avg_client_loss']:.4f}")
            print(f"    Test Accuracy   : {log['accuracy']:.4f}")
            print(f"    Test F1-Score   : {log['f1']:.4f}")
            if log["roc_auc"]:
                print(f"    Test ROC-AUC    : {log['roc_auc']:.4f}")
            print(f"    Round time      : {elapsed:.2f}s")

        print(f"\n{'='*65}")
        print("  FEDERATED TRAINING COMPLETE")
        print(f"  Final Accuracy : {self.round_logs[-1]['accuracy']:.4f}")
        print(f"  Final F1-Score : {self.round_logs[-1]['f1']:.4f}")
        print(f"{'='*65}\n")

        return self.round_logs

    # ── Final detailed evaluation ─────────────────────────────────────────────

    def final_evaluation(self):
        """Print a detailed final evaluation report."""
        y_pred = self.global_model.predict(self.X_test)
        y_prob = self.global_model.predict_proba(self.X_test)
        metrics = compute_metrics(self.y_test, y_pred, y_prob)
        print("\n" + "=" * 55)
        print("  FINAL GLOBAL MODEL EVALUATION")
        print("=" * 55)
        print_metrics(metrics, prefix="Federated")
        return metrics
