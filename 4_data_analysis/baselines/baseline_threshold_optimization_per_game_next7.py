# 4_data_analysis/baselines/baseline_threshold_optimization_per_game_next7.py

import os
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


# -----------------------------
# Config
# -----------------------------

DATA_FP = os.path.join("1_datasets", "processed", "per_game_next7.parquet")
LABEL_COL = "y_injured_next7"

FEATURE_COLS = [
    # schedule / fatigue features
    "is_b2b",
    "is_3in4",
    "is_5in7",
    "games_last_4d",
    "games_last_7d",
    "travel_miles",
    "avg_leg_miles",
    # player physical + prior injuries
    "height_in",
    "weight_lb",
    "age",
    "experience",
    "prior_injured_any_1y",
    "prior_injury_events_1y",
    "prior_injured_any_3y",
    "prior_injury_events_3y",
    "prior_injury_count_career",
    # interactions / engineered features (if present)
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

COST_FP = 1.0  # cost of a false positive
COST_FN = 5.0  # cost of a false negative (missing an injury)


# -----------------------------
# Metrics helper
# -----------------------------


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    cost_fp: float = COST_FP,
    cost_fn: float = COST_FN,
) -> dict:
    """
    Compute metrics for a given threshold.
    F1 is computed correctly via sklearn.f1_score (range [0, 1]).
    """
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = (recall + specificity) / 2.0

    cost = cost_fp * fp + cost_fn * fn

    return {
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "cost": cost,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


# -----------------------------
# Main
# -----------------------------


def main():
    # 1) Load data
    print(f"[load] {DATA_FP}")
    df = pd.read_parquet(DATA_FP)
    print(f"[info] shape={df.shape}")
    if LABEL_COL not in df.columns:
        raise ValueError(f"Label column '{LABEL_COL}' not found in dataset.")

    pos_rate = df[LABEL_COL].mean()
    print(f"[info] positive rate: {pos_rate:.4f}")

    # Ensure all requested features exist; drop any missing ones with a warning
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print("[warn] missing feature columns (will be ignored):", missing)
    used_features = [c for c in FEATURE_COLS if c in df.columns]
    print("Feature columns used:", used_features)

    X = df[used_features].astype(float)
    y = df[LABEL_COL].astype(int).values

    # 2) Train/val/test split: 60/20/20 (same as other scripts)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.25,  # 0.25 of 0.8 -> 0.2 of full
        random_state=42,
        stratify=y_temp,
    )

    print("\n[split] sizes:")
    print(f"  train: {len(X_train)}")
    print(f"  val  : {len(X_val)}")
    print(f"  test : {len(X_test)}")

    # 3) XGBoost model (same spirit as baseline_xgboost_per_game_next7 tuned)
    n_pos_train = y_train.sum()
    n_neg_train = len(y_train) - n_pos_train
    scale_pos_weight = n_neg_train / n_pos_train
    print(f"\n[xgb] scale_pos_weight (neg/pos in train) = {scale_pos_weight:.3f}")

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        tree_method="hist",
        max_depth=4,
        learning_rate=0.1,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    # 4) Evaluate base AUC on test set
    y_test_prob = model.predict_proba(X_test)[:, 1]
    auc_test = roc_auc_score(y_test, y_test_prob)
    print("\n=== Base model (probabilities) ===")
    print(f"AUC (test): {auc_test:.3f}")

    # 5) Threshold sweep on test set
    thresholds = np.linspace(0.05, 0.95, 19)  # 0.05, 0.10, ..., 0.95
    metrics_list = []

    for thr in thresholds:
        m = compute_metrics(y_test, y_test_prob, thr)
        metrics_list.append(m)

    # Choose best thresholds
    best_f1 = max(metrics_list, key=lambda d: d["f1"])
    best_recall = max(metrics_list, key=lambda d: d["recall"])
    best_bal_acc = max(metrics_list, key=lambda d: d["balanced_accuracy"])
    best_cost = min(metrics_list, key=lambda d: d["cost"])

    print("\n=== Threshold optimization summary (per-game next7) ===\n")

    def print_summary(name: str, m: dict):
        print(f"Best by {name}: threshold = {m['threshold']:.3f}")
        print(
            f"  accuracy={m['accuracy']:.3f}, "
            f"precision={m['precision']:.3f}, "
            f"recall={m['recall']:.3f}, "
            f"f1={m['f1']:.3f}, "
            f"specificity={m['specificity']:.3f}, "
            f"balanced_accuracy={m['balanced_accuracy']:.3f}, "
            f"cost={m['cost']}, "
            f"tp={m['tp']:.0f}, fp={m['fp']:.0f}, "
            f"fn={m['fn']:.0f}, tn={m['tn']:.0f}\n"
        )

    print_summary("f1", best_f1)
    print_summary("recall", best_recall)
    print_summary("balanced_accuracy", best_bal_acc)
    print_summary("cost", best_cost)

    # 6) Classification report at cost-optimal threshold
    thr_cost_opt = best_cost["threshold"]
    y_test_pred_cost = (y_test_prob >= thr_cost_opt).astype(int)

    print(
        f"=== Classification report at cost-optimal threshold (threshold={thr_cost_opt:.3f}) ==="
    )
    print(classification_report(y_test, y_test_pred_cost, digits=3))


if __name__ == "__main__":
    main()
