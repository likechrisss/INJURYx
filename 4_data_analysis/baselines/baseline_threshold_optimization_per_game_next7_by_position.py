"""
Per-position threshold optimization for per_game_next7 XGBoost model.

- Uses per_game_next7.parquet (with position cluster columns added).
- Trains a separate XGBoost model for each position cluster.
- Optimizes decision threshold on the test set for several criteria:
  * max F1
  * max recall
  * max balanced accuracy
  * min cost (with configurable FN/FP cost)
"""

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


DATA_PATH = Path("1_datasets/processed/per_game_next7.parquet")

# Same feature set you used for the global per_game_next7 model
FEATURE_COLS = [
    "is_b2b",
    "is_3in4",
    "is_5in7",
    "games_last_4d",
    "games_last_7d",
    "travel_miles",
    "avg_leg_miles",
    "height_in",
    "weight_lb",
    "age",
    "experience",
    "prior_injured_any_1y",
    "prior_injury_events_1y",
    "prior_injured_any_3y",
    "prior_injury_events_3y",
    "prior_injury_count_career",
    "fatigue4_x_prior_count",
    "fatigue7_x_prior_count",
    "b2b_x_prior1y",
    "threein4_x_prior1y",
    "fivein7_x_prior1y",
    "travel_x_prior_count",
    "travel_x_prior1y",
    "age_x_games4d",
    "age_x_games7d",
    "weight_x_games4d",
    "weight_x_games7d",
    "age_sq",
    "experience_sq",
    "log_travel_miles",
    "log_avg_leg_miles",
    "bmi_like",
    "height_x_weight",
]


def eval_thresholds(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds=None,
    cost_fp: float = 1.0,
    cost_fn: float = 5.0,
) -> pd.DataFrame:
    """
    Evaluate a grid of thresholds and compute a bunch of metrics.

    Returns a DataFrame with one row per threshold.
    """
    if thresholds is None:
        thresholds = np.arange(0.05, 0.951, 0.05)

    rows = []
    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        acc = (tp + tn) / (tp + tn + fp + fn)
        # Handle zero-division gracefully
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        bal_acc = balanced_accuracy_score(y_true, y_pred)
        cost = cost_fp * fp + cost_fn * fn

        rows.append(
            {
                "threshold": thr,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "specificity": specificity,
                "balanced_accuracy": bal_acc,
                "cost": cost,
                "tp": float(tp),
                "fp": float(fp),
                "fn": float(fn),
                "tn": float(tn),
            }
        )

    return pd.DataFrame(rows)


def run_for_cluster(df: pd.DataFrame, cluster_col: str) -> None:
    """
    Run XGBoost + threshold optimization for a single position cluster.
    cluster_col is the boolean 0/1 column indicating membership in that cluster.
    """
    cluster_name = cluster_col  # for printing

    mask = df[cluster_col] == 1
    df_c = df.loc[mask].copy()

    if df_c.empty:
        print(f"\n[{cluster_name}] no rows, skipping.")
        return

    print(f"\n[{cluster_name}] rows: {len(df_c)}, positive rate: {df_c['y_injured_next7'].mean():.4f}")

    # Ensure all feature columns exist for this cluster
    missing = [c for c in FEATURE_COLS if c not in df_c.columns]
    if missing:
        print(f"[{cluster_name}] WARNING: missing feature columns: {missing}")
        print(f"[{cluster_name}] Skipping this cluster due to missing features.")
        return

    X = df_c[FEATURE_COLS].copy()
    y = df_c["y_injured_next7"].astype(int).values

    # Train/val/test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.4,
        random_state=42,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=42,
        stratify=y_temp,
    )

    print(f"[{cluster_name}] split sizes: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # scale_pos_weight
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    scale_pos_weight = n_neg / n_pos if n_pos > 0 else 1.0
    print(f"[{cluster_name}] scale_pos_weight (neg/pos) = {scale_pos_weight:.3f}")

    # XGBoost model (same style as previous per-game next7 models)
    model = XGBClassifier(
        max_depth=3,
        learning_rate=0.05,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        n_jobs=4,
        random_state=42,
    )

    model.fit(X_train, y_train)

    # Base performance on test
    y_proba_test = model.predict_proba(X_test)[:, 1]
    auc_test = roc_auc_score(y_test, y_proba_test)
    print(f"\n[{cluster_name}] === Base model (probabilities) ===")
    print(f"[{cluster_name}] AUC (test): {auc_test:.3f}")

    # Threshold optimization on test set
    scores = eval_thresholds(y_test, y_proba_test)

    # Best by each criterion
    best_f1 = scores.loc[scores["f1"].idxmax()]
    best_recall = scores.loc[scores["recall"].idxmax()]
    best_balacc = scores.loc[scores["balanced_accuracy"].idxmax()]
    best_cost = scores.loc[scores["cost"].idxmin()]

    print(f"\n[{cluster_name}] === Threshold optimization summary ===\n")

    def _print_row(label: str, row: pd.Series) -> None:
        print(
            f"{label}: threshold = {row['threshold']:.3f}\n"
            f"  accuracy={row['accuracy']:.3f}, "
            f"precision={row['precision']:.3f}, "
            f"recall={row['recall']:.3f}, "
            f"f1={row['f1']:.3f}, "
            f"specificity={row['specificity']:.3f}, "
            f"balanced_accuracy={row['balanced_accuracy']:.3f}, "
            f"cost={row['cost']:.1f}, "
            f"tp={row['tp']:.0f}, fp={row['fp']:.0f}, fn={row['fn']:.0f}, tn={row['tn']:.0f}\n"
        )

    _print_row("Best by f1", best_f1)
    _print_row("Best by recall", best_recall)
    _print_row("Best by balanced_accuracy", best_balacc)
    _print_row("Best by cost", best_cost)

    # Classification report at cost-optimal threshold
    thr_cost = best_cost["threshold"]
    y_pred_cost = (y_proba_test >= thr_cost).astype(int)

    print(f"[{cluster_name}] === Classification report at cost-optimal threshold (threshold={thr_cost:.3f}) ===")
    print(classification_report(y_test, y_pred_cost, digits=3))


def main() -> None:
    print(f"[load] {DATA_PATH}")
    df = pd.read_parquet(DATA_PATH)
    print(f"[info] shape={df.shape}")
    if "y_injured_next7" not in df.columns:
        raise ValueError("per_game_next7.parquet must contain 'y_injured_next7' column.")

    print(f"[info] positive rate: {df['y_injured_next7'].mean():.4f}")

    # Detect cluster columns automatically: anything ending with "_cluster"
    cluster_cols = [c for c in df.columns if c.lower().endswith("_cluster")]
    if not cluster_cols:
        raise ValueError("No position cluster columns found (expected columns ending with '_cluster').")

    print(f"[info] position cluster columns detected: {cluster_cols}")

    # Run per-cluster modelling + threshold optimization
    for c in cluster_cols:
        run_for_cluster(df, c)


if __name__ == "__main__":
    main()