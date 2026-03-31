"""
centralized_baseline.py
-----------------------
Trains a single model on the ENTIRE dataset (no privacy).

Used ONLY for comparison purposes — to show how much federated
learning trades off accuracy for privacy.

In a real hospital scenario this would require all hospitals to
share raw patient data with a central entity, which is:
  • Illegal under HIPAA / GDPR
  • Ethically problematic
  • A single point of data breach failure

This baseline exists to demonstrate the accuracy gap (usually small!)
between centralized and federated approaches.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from models.heart_model import HeartDiseaseNet
from utils.metrics import compute_metrics, print_metrics


def train_centralized(X_train, y_train, X_test, y_test,
                      epochs=50, lr=0.01, batch_size=32):
    """
    Train a single neural network on all training data centrally.

    Returns
    -------
    model   : trained HeartDiseaseNet
    metrics : evaluation dict on test set
    history : list of per-epoch losses
    """
    print("\n" + "=" * 55)
    print("  CENTRALIZED BASELINE TRAINING")
    print(f"  Training samples : {len(X_train)}")
    print(f"  Test samples     : {len(X_test)}")
    print(f"  Epochs           : {epochs}")
    print("=" * 55)

    model = HeartDiseaseNet(input_dim=X_train.shape[1], lr=lr)
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        verbose=True,
    )

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    metrics = compute_metrics(y_test, y_pred, y_prob)

    print("\n  CENTRALIZED MODEL EVALUATION")
    print("=" * 55)
    print_metrics(metrics, prefix="Centralized")

    return model, metrics, history
