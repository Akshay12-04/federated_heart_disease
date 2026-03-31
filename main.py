"""
main.py
-------
Entry point for the Federated Learning Heart Disease Prediction project.

Usage
-----
  python main.py                          # default 5 hospitals, 10 rounds
  python main.py --hospitals 3 --rounds 15
  python main.py --hospitals 5 --rounds 10 --dp_noise 0.005
  python main.py --non_iid               # non-IID hospital data split

What this script does
---------------------
1.  Load and preprocess dataset
2.  Split data into hospital shards (simulate data silos)
3.  Run federated training (FedAvg) for N rounds
4.  Train a centralized baseline (for comparison)
5.  Evaluate and compare both models
6.  Generate all visualisation plots
7.  Print final summary
"""

import argparse
import os
import sys
import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "utils"))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "client"))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "server"))
sys.path.insert(0, os.path.join(BASE_DIR, "src", "models"))

from src.utils.data_preprocessor import load_and_preprocess, split_into_hospital_shards
from src.client.hospital_client   import HospitalClient
from src.server.federated_server  import FederatedServer
from src.models.centralized_baseline import train_centralized
from src.utils.visualizer import (
    plot_fl_rounds, plot_centralized_loss, plot_comparison,
    plot_confusion_matrix, plot_hospital_distribution, plot_summary_dashboard,
)
from src.utils.metrics import compute_metrics


# ── CLI arguments ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Federated Learning for Heart Disease Prediction"
    )
    p.add_argument("--data",       default="data/heart_disease_risk_dataset_earlymed.csv",
                   help="Path to dataset CSV (default: data/heart_disease_risk_dataset_earlymed.csv)")
    p.add_argument("--hospitals",  type=int, default=5,
                   help="Number of hospitals / FL clients (default: 5)")
    p.add_argument("--rounds",     type=int, default=10,
                   help="Number of FL communication rounds (default: 10)")
    p.add_argument("--local_epochs", type=int, default=5,
                   help="Local training epochs per round (default: 5)")
    p.add_argument("--lr",         type=float, default=0.01,
                   help="Learning rate (default: 0.01)")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--fraction",   type=float, default=1.0,
                   help="Fraction of hospitals selected per round (default: 1.0)")
    p.add_argument("--non_iid",    action="store_true",
                   help="Use non-IID data split (different demographics per hospital)")
    p.add_argument("--dp_noise",   type=float, default=0.0,
                   help="Differential privacy noise scale (0 = disabled, e.g. 0.005)")
    p.add_argument("--dp_clip",    type=float, default=1.0,
                   help="DP gradient clip norm (default 1.0 when DP enabled)")
    p.add_argument("--central_epochs", type=int, default=50,
                   help="Epochs for centralized baseline (default: 50)")
    p.add_argument("--seed",       type=int, default=42)
    return p.parse_args()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    np.random.seed(args.seed)
    os.makedirs("outputs", exist_ok=True)

    data_path = os.path.join(BASE_DIR, args.data)

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 1: Load & preprocess data
    # ──────────────────────────────────────────────────────────────────────────
    print("\n[Step 1] Loading and preprocessing dataset …")
    X, y, scaler = load_and_preprocess(data_path)

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 2: Split into hospital shards
    # ──────────────────────────────────────────────────────────────────────────
    print(f"\n[Step 2] Splitting data into {args.hospitals} hospital shards "
          f"({'non-IID' if args.non_iid else 'IID'}) …")
    hospital_shards, X_test, y_test = split_into_hospital_shards(
        X, y,
        n_hospitals=args.hospitals,
        iid=not args.non_iid,
        random_state=args.seed,
    )
    print(f"  Global test set: {len(X_test)} samples")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 3: Create hospital clients
    # ──────────────────────────────────────────────────────────────────────────
    print(f"\n[Step 3] Initialising hospital clients …")
    clients = []
    for i, (Xh, yh) in enumerate(hospital_shards):
        client = HospitalClient(
            client_id    = i + 1,
            X_train      = Xh,
            y_train      = yh,
            local_epochs = args.local_epochs,
            batch_size   = args.batch_size,
            lr           = args.lr,
            dp_noise_scale = args.dp_noise,
            dp_clip_norm   = args.dp_clip if args.dp_noise > 0 else 0.0,
        )
        clients.append(client)
        print(f"  {client}")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 4: Federated training
    # ──────────────────────────────────────────────────────────────────────────
    print(f"\n[Step 4] Starting federated training …")
    server = FederatedServer(
        input_dim    = X.shape[1],
        X_test       = X_test,
        y_test       = y_test,
        fraction_fit = args.fraction,
        random_state = args.seed,
    )
    round_logs = server.run(clients, n_rounds=args.rounds)

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 5: Final federated evaluation
    # ──────────────────────────────────────────────────────────────────────────
    fed_metrics = server.final_evaluation()

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 6: Centralized baseline
    # ──────────────────────────────────────────────────────────────────────────
    print(f"\n[Step 6] Training centralized baseline (no privacy) …")
    # Re-assemble training data (this is what we CANNOT do in reality)
    X_train_all = np.vstack([Xh for Xh, _ in hospital_shards])
    y_train_all = np.concatenate([yh for _, yh in hospital_shards])

    _, central_metrics, central_history = train_centralized(
        X_train_all, y_train_all, X_test, y_test,
        epochs=args.central_epochs, lr=args.lr,
    )

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 7: Visualisations
    # ──────────────────────────────────────────────────────────────────────────
    print("\n[Step 7] Generating visualisations …")
    plot_fl_rounds(round_logs,
                   save_path=os.path.join(BASE_DIR, "outputs/fl_training_curves.png"))
    plot_centralized_loss(central_history,
                          save_path=os.path.join(BASE_DIR, "outputs/centralized_loss.png"))
    plot_comparison(central_metrics, fed_metrics,
                    save_path=os.path.join(BASE_DIR, "outputs/comparison.png"))
    plot_confusion_matrix(fed_metrics["confusion_matrix"],
                          save_path=os.path.join(BASE_DIR, "outputs/confusion_matrix.png"))
    plot_hospital_distribution(hospital_shards,
                               save_path=os.path.join(BASE_DIR, "outputs/hospital_distribution.png"))
    plot_summary_dashboard(
        round_logs, central_metrics, fed_metrics,
        fed_metrics["confusion_matrix"],
        save_path=os.path.join(BASE_DIR, "outputs/summary_dashboard.png"),
    )

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 8: Print final comparison table
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL COMPARISON: CENTRALIZED vs FEDERATED")
    print("=" * 60)
    print(f"  {'Metric':<15} {'Centralized':>14} {'Federated':>12}")
    print(f"  {'-'*42}")
    for m in ["accuracy", "precision", "recall", "f1"]:
        c_val = central_metrics[m]
        f_val = fed_metrics[m]
        diff  = f_val - c_val
        sign  = "+" if diff >= 0 else ""
        print(f"  {m.capitalize():<15} {c_val:>14.4f} {f_val:>12.4f}  "
              f"({sign}{diff:.4f})")
    print("=" * 60)
    print("\n  [OK] All visualisations saved to outputs/")
    print("  [OK] Federated model preserves patient privacy.")
    if args.dp_noise > 0:
        print(f"  [OK] Differential privacy active (sigma={args.dp_noise})")
    print()


if __name__ == "__main__":
    main()
