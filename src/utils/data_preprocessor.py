"""
data_preprocessor.py
---------------------
Handles loading, cleaning, normalizing, and splitting the heart disease
dataset into multiple hospital (client) shards to simulate a real-world
federated learning scenario.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os


# ── Column metadata ──────────────────────────────────────────────────────────
LEGACY_FEATURE_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
LEGACY_TARGET_COL = "target"
EARLYMED_TARGET_COL = "Heart_Risk"


def get_feature_and_target_columns(df: pd.DataFrame):
    """
    Infer feature / target columns from known dataset schemas.

    Supports:
    - Legacy Cleveland-style dataset (`target`)
    - EarlyMed risk dataset (`Heart_Risk`)
    """
    if EARLYMED_TARGET_COL in df.columns:
        feature_cols = [c for c in df.columns if c != EARLYMED_TARGET_COL]
        return feature_cols, EARLYMED_TARGET_COL

    required = LEGACY_FEATURE_COLS + [LEGACY_TARGET_COL]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(
            "Unsupported dataset schema. Missing expected columns: "
            f"{missing_cols}. Expected either legacy heart.csv or EarlyMed schema."
        )
    return LEGACY_FEATURE_COLS, LEGACY_TARGET_COL


def load_and_preprocess(data_path: str):
    """
    Load dataset, handle edge cases, and return scaled feature matrix + labels.

    Returns
    -------
    X_scaled : np.ndarray  – shape (n, 13)
    y         : np.ndarray  – shape (n,)
    scaler    : StandardScaler fitted on the full dataset
    """
    df = pd.read_csv(data_path)

    feature_cols, target_col = get_feature_and_target_columns(df)

    # ── 2. Handle missing / zero values ──────────────────────────────────────
    # Legacy-specific cleaning for physiologically invalid measurements.
    if "chol" in df.columns:
        df["chol"] = df["chol"].replace(0, np.nan)
        df["chol"] = df["chol"].fillna(df["chol"].median())
    if "trestbps" in df.columns:
        df["trestbps"] = df["trestbps"].replace(0, np.nan)
        df["trestbps"] = df["trestbps"].fillna(df["trestbps"].median())

    # Drop any remaining NaNs
    df.dropna(inplace=True)

    # ── 3. Separate features and target ──────────────────────────────────────
    X = df[feature_cols].values.astype(np.float32)
    y = df[target_col].values.astype(np.int32)

    # ── 4. Feature scaling (StandardScaler) ──────────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"[DataPreprocessor] Dataset loaded -> {X_scaled.shape[0]} samples, "
          f"{X_scaled.shape[1]} features | "
          f"Positive={y.sum()} | Negative={(y==0).sum()}")

    return X_scaled.astype(np.float32), y, scaler


def split_into_hospital_shards(
    X: np.ndarray,
    y: np.ndarray,
    n_hospitals: int = 5,
    test_ratio: float = 0.20,
    random_state: int = 42,
    iid: bool = True,
):
    """
    Split data into:
      • A global hold-out test set (test_ratio of full data)
      • n_hospitals training shards (simulating hospital data silos)

    Parameters
    ----------
    iid   : If True  → uniform random split (each hospital sees all demographics)
            If False → non-IID split (sort by age; older patients go to later hospitals)
                       This is more realistic — different hospitals serve different populations.

    Returns
    -------
    hospital_shards : list of (X_train, y_train) tuples
    X_test, y_test  : global test set
    """
    # Hold-out global test set first
    X_train_all, X_test, y_train_all, y_test = train_test_split(
        X, y, test_size=test_ratio, stratify=y, random_state=random_state
    )

    n = len(X_train_all)

    if not iid:
        # Non-IID: sort by age (first feature) so hospitals see different demographics
        sort_idx = np.argsort(X_train_all[:, 0])
        X_train_all = X_train_all[sort_idx]
        y_train_all = y_train_all[sort_idx]

    # Divide into n_hospitals equal-ish shards
    indices = np.arange(n)
    if iid:
        rng = np.random.default_rng(random_state)
        rng.shuffle(indices)

    shards = np.array_split(indices, n_hospitals)
    hospital_shards = [(X_train_all[idx], y_train_all[idx]) for idx in shards]

    for i, (Xh, yh) in enumerate(hospital_shards):
        pos_rate = yh.mean() * 100
        print(f"  [Hospital {i+1}] {len(Xh)} samples | "
              f"Positive rate: {pos_rate:.1f}%")

    return hospital_shards, X_test, y_test
