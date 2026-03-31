"""
metrics.py
----------
Evaluation helpers — centralises all sklearn metric calls so other
modules stay lean.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, roc_auc_score,
)


def compute_metrics(y_true, y_pred, y_prob=None):
    """
    Returns a dict with common classification metrics.

    Parameters
    ----------
    y_true : array-like of ints
    y_pred : array-like of ints  (thresholded predictions)
    y_prob : array-like of floats (probability for positive class) – optional
    """
    metrics = {
        "accuracy":  accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall":    recall_score(y_true, y_pred, zero_division=0),
        "f1":        f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
        except Exception:
            metrics["roc_auc"] = None
    return metrics


def print_metrics(metrics: dict, prefix: str = ""):
    tag = f"[{prefix}] " if prefix else ""
    print(f"{tag}Accuracy : {metrics['accuracy']:.4f}")
    print(f"{tag}Precision: {metrics['precision']:.4f}")
    print(f"{tag}Recall   : {metrics['recall']:.4f}")
    print(f"{tag}F1-Score : {metrics['f1']:.4f}")
    if "roc_auc" in metrics and metrics["roc_auc"] is not None:
        print(f"{tag}ROC-AUC  : {metrics['roc_auc']:.4f}")
    print(f"{tag}Confusion Matrix:\n{metrics['confusion_matrix']}")
