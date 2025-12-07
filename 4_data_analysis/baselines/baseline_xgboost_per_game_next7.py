import os
import sys
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
from xgboost import XGBClassifier

# ---------- Config ----------
DATA_FP = os.path.join("1_datasets", "processed", "per_game_next7.parquet")

# Base features: schedule + risk + interactions
BASE_FEATURE_COLS = [
    # schedule / workload
    "is_b2b",
    "is_3in4",
    "is_5in7",
    "games_last_4d",
    "games_last_7d",
    "travel_miles",
    "avg_leg_miles",

    # player physical / history
    "height_in",
    "weight_lb",
    "age",
    "experience",
    "prior_injured_any_1y",
    "prior_injury_events_1y",
    "prior_injured_any_3y",
    "prior_injury_events_3y",
    "prior_injury_count_career",

    # interactions & non-linear terms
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

# Deduplicate while preserving order
FEATURE_COLS = list(dict.fromkeys(BASE_FEATURE_COLS))


def main():
    abs_fp = os.path.abspath(DATA_FP)
    print(f"[load] {abs_fp}")
    df = pd.read_parquet(DATA_FP)
    print(f"[info] shape={df.shape}")

    if "y_injured_next7" not in df.columns:
        raise ValueError("Column 'y_injured_next7' not found in per_game_next7.parquet")

    y = df["y_injured_next7"].astype(int).values

    # Check features actually exist
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"[warn] missing feature columns in data, will drop them: {missing}")

    used_features = [c for c in FEATURE_COLS if c in df.columns]

    print("Feature columns used:", used_features)
    print(f"rows: {len(df)}")
    print(f"positive labels: {(y == 1).sum()}")
    print(f"positive rate: {(y == 1).mean():.4f}\n")

    # XGBoost + pandas can be finicky, so force numeric + NumPy
    X = df[used_features].astype(float).to_numpy()

    # Train/val/test split (same 60/20/20 logic as before)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    print("[split] sizes:")
    print(f"  train: {len(X_train)}")
    print(f"  val  : {len(X_val)}")
    print(f"  test : {len(X_test)}\n")

    # class imbalance handling
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    print(f"[xgb] scale_pos_weight (neg/pos in train) = {scale_pos_weight:.3f}\n")

    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        max_depth=3,
        learning_rate=0.1,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        n_jobs=4,
        # use_label_encoder is ignored in recent xgboost, but we can be explicit
        use_label_encoder=False,
    )

    model.fit(X_train, y_train)

    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_proba)
    print("=== Per-game next7 XGBoost (risk + interactions) ===")
    print(f"AUC: {auc:.3f}\n")

    print(classification_report(y_test, y_pred, digits=3))

    # feature importances
    importances = model.feature_importances_
    imp_df = (
        pd.DataFrame({"feature": used_features, "importance": importances})
        .sort_values("importance", ascending=False)
    )

    print("\nXGBoost feature importances (top 25):")
    print(imp_df.head(25).to_string(index=False))


if __name__ == "__main__":
    main()