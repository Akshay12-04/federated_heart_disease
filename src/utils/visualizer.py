"""
visualizer.py
-------------
All plotting functions for the federated learning project.

Plots generated:
  1. Training loss per FL round (federated)
  2. Federated accuracy per round
  3. Centralized training loss curve
  4. Centralized vs Federated metric comparison bar chart
  5. Confusion matrix (federated global model)
  6. Hospital data distribution
  7. FL system architecture diagram (text-based ASCII in console)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os


# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "text.color":       "#e6edf3",
    "axes.labelcolor":  "#e6edf3",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "axes.titlecolor":  "#e6edf3",
    "axes.grid":        True,
    "grid.color":       "#21262d",
    "grid.linestyle":   "--",
    "grid.alpha":       0.7,
    "font.family":      "monospace",
})

ACCENT_GREEN  = "#3fb950"
ACCENT_BLUE   = "#58a6ff"
ACCENT_ORANGE = "#f78166"
ACCENT_PURPLE = "#bc8cff"
ACCENT_YELLOW = "#e3b341"


def save(fig, path, tight=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"  [Saved] {path}")
    plt.close(fig)


# ── 1. FL round metrics ───────────────────────────────────────────────────────

def plot_fl_rounds(round_logs, save_path="outputs/fl_training_curves.png"):
    rounds  = [r["round"]            for r in round_logs]
    losses  = [r["avg_client_loss"]  for r in round_logs]
    acc     = [r["accuracy"]         for r in round_logs]
    f1      = [r["f1"]               for r in round_logs]
    auc     = [r["roc_auc"] or 0     for r in round_logs]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Federated Learning — Training Progress",
                 fontsize=15, fontweight="bold", color="#e6edf3", y=1.01)

    def _line(ax, x, y, label, color, ylabel, title):
        ax.plot(x, y, color=color, linewidth=2.2, marker="o",
                markersize=5, markerfacecolor="#0d1117")
        ax.fill_between(x, y, alpha=0.12, color=color)
        ax.set_xlabel("Communication Round", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)

    _line(axes[0,0], rounds, losses, "Client Loss",  ACCENT_ORANGE,
          "Avg Client Loss",  "Average Client Training Loss")
    _line(axes[0,1], rounds, acc,    "Accuracy",     ACCENT_GREEN,
          "Accuracy",          "Global Model Accuracy")
    _line(axes[1,0], rounds, f1,     "F1-Score",     ACCENT_BLUE,
          "F1-Score",          "Global Model F1-Score")
    _line(axes[1,1], rounds, auc,    "ROC-AUC",      ACCENT_PURPLE,
          "ROC-AUC",           "Global Model ROC-AUC")

    save(fig, save_path)


# ── 2. Centralized training loss ──────────────────────────────────────────────

def plot_centralized_loss(history, save_path="outputs/centralized_loss.png"):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(range(1, len(history) + 1), history,
            color=ACCENT_YELLOW, linewidth=2.2)
    ax.fill_between(range(1, len(history) + 1), history,
                    alpha=0.12, color=ACCENT_YELLOW)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.set_title("Centralized Training — Loss Curve",
                 fontsize=12, fontweight="bold")
    save(fig, save_path)


# ── 3. Centralized vs Federated comparison ────────────────────────────────────

def plot_comparison(central_metrics, fed_metrics,
                    save_path="outputs/comparison.png"):
    metric_names = ["accuracy", "precision", "recall", "f1"]
    labels       = ["Accuracy", "Precision", "Recall", "F1-Score"]

    c_vals = [central_metrics[m] for m in metric_names]
    f_vals = [fed_metrics[m]     for m in metric_names]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width/2, c_vals, width, label="Centralized",
                   color=ACCENT_ORANGE, alpha=0.85)
    bars2 = ax.bar(x + width/2, f_vals, width, label="Federated",
                   color=ACCENT_GREEN,  alpha=0.85)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                fontsize=9, color=ACCENT_ORANGE)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", va="bottom",
                fontsize=9, color=ACCENT_GREEN)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Centralized vs Federated — Performance Comparison",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    save(fig, save_path)


# ── 4. Confusion matrix ───────────────────────────────────────────────────────

def plot_confusion_matrix(cm, title="Federated Global Model",
                          save_path="outputs/confusion_matrix.png"):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"],
                linewidths=0.5, ax=ax,
                annot_kws={"size": 13, "weight": "bold"})
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual",    fontsize=11)
    ax.set_title(f"Confusion Matrix — {title}", fontsize=12, fontweight="bold")
    save(fig, save_path)


# ── 5. Hospital data distribution ─────────────────────────────────────────────

def plot_hospital_distribution(hospital_shards,
                                save_path="outputs/hospital_distribution.png"):
    ids      = [f"H{i+1}" for i in range(len(hospital_shards))]
    sizes    = [len(y) for _, y in hospital_shards]
    pos_rate = [y.mean() * 100 for _, y in hospital_shards]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Hospital Data Distribution", fontsize=13,
                 fontweight="bold", color="#e6edf3")

    colors = [ACCENT_BLUE, ACCENT_GREEN, ACCENT_ORANGE,
              ACCENT_PURPLE, ACCENT_YELLOW][:len(ids)]
    ax1.bar(ids, sizes, color=colors, alpha=0.85)
    ax1.set_xlabel("Hospital")
    ax1.set_ylabel("Number of Patients")
    ax1.set_title("Dataset Size per Hospital", fontsize=11, fontweight="bold")
    for i, v in enumerate(sizes):
        ax1.text(i, v + 2, str(v), ha="center", fontsize=10)

    ax2.bar(ids, pos_rate, color=colors, alpha=0.85)
    ax2.axhline(y=50, color="#e6edf3", linestyle="--", linewidth=1, alpha=0.5,
                label="50% baseline")
    ax2.set_xlabel("Hospital")
    ax2.set_ylabel("Positive Rate (%)")
    ax2.set_title("Heart Disease Positive Rate per Hospital",
                  fontsize=11, fontweight="bold")
    ax2.legend()
    for i, v in enumerate(pos_rate):
        ax2.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=10)

    save(fig, save_path)


# ── 6. All-in-one summary dashboard ──────────────────────────────────────────

def plot_summary_dashboard(round_logs, central_metrics, fed_metrics, cm,
                            save_path="outputs/summary_dashboard.png"):
    """One figure with 4 key plots for the project report."""
    rounds = [r["round"] for r in round_logs]
    acc    = [r["accuracy"] for r in round_logs]
    f1     = [r["f1"]       for r in round_logs]

    fig = plt.figure(figsize=(15, 10))
    fig.suptitle("Federated Learning for Heart Disease Prediction — Summary",
                 fontsize=14, fontweight="bold", color="#e6edf3")

    # ── a) Round accuracy
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.plot(rounds, acc, color=ACCENT_GREEN, marker="o", linewidth=2)
    ax1.fill_between(rounds, acc, alpha=0.1, color=ACCENT_GREEN)
    ax1.set_title("Federated Accuracy per Round")
    ax1.set_xlabel("Round"); ax1.set_ylabel("Accuracy")
    ax1.set_xticks(rounds)

    # ── b) Round F1
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(rounds, f1, color=ACCENT_BLUE, marker="s", linewidth=2)
    ax2.fill_between(rounds, f1, alpha=0.1, color=ACCENT_BLUE)
    ax2.set_title("Federated F1-Score per Round")
    ax2.set_xlabel("Round"); ax2.set_ylabel("F1-Score")
    ax2.set_xticks(rounds)

    # ── c) Comparison bar
    ax3 = fig.add_subplot(2, 3, 3)
    mnames = ["accuracy", "precision", "recall", "f1"]
    xlabels = ["Acc", "Prec", "Rec", "F1"]
    x = np.arange(4)
    ax3.bar(x - 0.2, [central_metrics[m] for m in mnames], 0.38,
            label="Centralized", color=ACCENT_ORANGE, alpha=0.85)
    ax3.bar(x + 0.2, [fed_metrics[m] for m in mnames], 0.38,
            label="Federated", color=ACCENT_GREEN, alpha=0.85)
    ax3.set_xticks(x); ax3.set_xticklabels(xlabels)
    ax3.set_ylim(0, 1.15); ax3.legend(fontsize=8)
    ax3.set_title("Centralized vs Federated")

    # ── d) Confusion matrix
    ax4 = fig.add_subplot(2, 3, (4, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No Disease", "Disease"],
                yticklabels=["No Disease", "Disease"],
                ax=ax4, annot_kws={"size": 12, "weight": "bold"})
    ax4.set_title("Global Model Confusion Matrix")
    ax4.set_xlabel("Predicted"); ax4.set_ylabel("Actual")

    save(fig, save_path)
