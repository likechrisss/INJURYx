# 4_data_analysis/baselines/baseline_xgboost_per_game_next7_by_position.py

import os
import sys

# --- bootstrap so "python file.py" works from project root ---
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from injury_risk.utils import path, PROCESSED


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


def run_for_cluster(df: pd.DataFrame, mask: pd.Series, cluster_name: str) -> None:
    sub = df[mask].copy()
    n_rows = len(sub)
    if n_rows < 1000:
        print(f"\n[{cluster_name}] Skipping: only {n_rows} rows (<1000).", flush=True)
        return

    y = sub["y_injured_next7"].astype(int)
    X = sub[FEATURE_COLS].astype(float)

    pos_rate = y.mean()
    print(f"\n[{cluster_name}] rows: {n_rows}, positive rate: {pos_rate:.4f}", flush=True)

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
        random_state=43,
        stratify=y_temp,
    )

    print(
        f"[{cluster_name}] split sizes: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}",
        flush=True,
    )

    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / max(pos, 1)
    print(f"[{cluster_name}] scale_pos_weight (neg/pos) = {scale_pos_weight:.3f}", flush=True)

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        use_label_encoder=False,
        tree_method="hist",
        max_depth=3,
        learning_rate=0.05,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        n_jobs=4,
        reg_lambda=1.0,
        reg_alpha=0.0,
    )

    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    print(f"\n[{cluster_name}] AUC: {auc:.3f}", flush=True)
    print(f"\n[{cluster_name}] classification report (threshold=0.5):")
    print(classification_report(y_test, y_pred, digits=3))

    # feature importances
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print(f"\n[{cluster_name}] XGBoost feature importances (top 15):")
    print(importances.head(15))


def main():
    fp = path(PROCESSED, "per_game_next7.parquet")
    print(f"[load] {fp}", flush=True)
    df = pd.read_parquet(fp)
    print(f"[info] shape={df.shape}", flush=True)

    if "y_injured_next7" not in df.columns:
        raise ValueError("per_game_next7.parquet missing 'y_injured_next7' label column.")

    for col in FEATURE_COLS:
        if col not in df.columns:
            raise ValueError(f"Feature column '{col}' missing from per_game_next7.parquet.")

    # position cluster flags (added by per_game_add_position_clusters.py)
    needed_flags = [
        "is_guard_cluster",
        "is_wing_cluster",
        "is_forward_cluster",
        "is_big_cluster",
    ]
    for col in needed_flags:
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' missing. Run per_game_add_position_clusters.py first."
            )

    df["y_injured_next7"] = df["y_injured_next7"].astype(int)

    clusters = {
        "Guard_cluster": df["is_guard_cluster"] == True,
        "Wing_cluster": df["is_wing_cluster"] == True,
        "Forward_cluster": df["is_forward_cluster"] == True,
        "Big_cluster": df["is_big_cluster"] == True,
    }

    for name, mask in clusters.items():
        run_for_cluster(df, mask, name)


if __name__ == "__main__":
    main()
