import os
import sys
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

from xgboost import XGBClassifier

# --- bootstrap repo root & utils import ---
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))  # repo root from 4_data_analysis/baselines
SRC_PATH = os.path.join(ROOT, "2_data_preparation", "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from injury_risk.utils import path, PROCESSED  # noqa: E402


def load_dataset():
    fp = path(PROCESSED, "per_game_next7.parquet")
    df = pd.read_parquet(fp)
    print(f"[load] {fp} shape={df.shape}")

    # Core schedule/workload features already in per_game_dataset
    # (adapt list if you added more columns)
    candidate_cols = [
        "is_b2b",
        "is_3in4",
        "is_5in7",
        "games_last_4d",
        "games_last_7d",
        "travel_miles",
        "avg_leg_miles",
        "is_home",
        "is_away",
    ]

    # Only keep those that actually exist
    feature_cols = [c for c in candidate_cols if c in df.columns]
    print("Feature columns used:", feature_cols)

    # Target
    if "y_injured_next7" not in df.columns:
        raise SystemExit("[per_game_next7_xgb] 'y_injured_next7' column not found.")

    df = df.copy()
    df = df.dropna(subset=["y_injured_next7"])
    df["y_injured_next7"] = df["y_injured_next7"].astype(int)

    # Fill NaNs in features with 0 (reasonable for indicators/workload)
    df[feature_cols] = df[feature_cols].fillna(0.0)

    return df, feature_cols


def main():
    df, feature_cols = load_dataset()

    y = df["y_injured_next7"].values
    X = df[feature_cols].values

    print("rows:", len(df))
    print("positive labels:", int(y.sum()))
    print("positive rate:", y.mean())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Simple, reasonably strong baseline XGB config
    clf = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        max_depth=3,
        learning_rate=0.05,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.0,
        tree_method="hist",
        random_state=42,
        n_jobs=4,
    )

    clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, proba)
    print("\n=== Per-game next7 XGBoost baseline ===")
    print(f"AUC: {auc:.3f}\n")
    print(classification_report(y_test, preds, digits=3))

    # Feature importances
    importances = clf.feature_importances_
    fi = (
        pd.Series(importances, index=feature_cols)
        .sort_values(ascending=False)
        .to_frame("importance")
    )
    print("\nXGBoost feature importances:")
    print(fi.to_string())


if __name__ == "__main__":
    main()