import os
import sys
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

from xgboost import XGBClassifier

# --- bootstrap repo root & utils import ---
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))  # repo root
SRC_PATH = os.path.join(ROOT, "2_data_preparation", "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from injury_risk.utils import path, PROCESSED  # noqa: E402


def load_per_game():
    fp = path(PROCESSED, "per_game_dataset.parquet")
    print(f"[load] {fp}")
    df = pd.read_parquet(fp)

    # Ensure types
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
    df["person_id"] = pd.to_numeric(df["person_id"], errors="coerce").astype("Int64")

    # Basic sanity check on label
    if "y_injured_any" not in df.columns:
        raise RuntimeError("per_game_dataset missing 'y_injured_any'")

    df = df.dropna(subset=["y_injured_any"]).copy()
    df["y_injured_any"] = df["y_injured_any"].astype(int)

    # Create a simple home/away binary feature
    if "home_away" in df.columns:
        # In your schedules: H=home, A=away
        df["is_home"] = (df["home_away"] == "H").astype(int)
        df["is_away"] = (df["home_away"] == "A").astype(int)
    else:
        df["is_home"] = 0
        df["is_away"] = 0

    # These should exist from per_game_dataset.py
    default_cols = {
        "is_b2b": 0,
        "is_3in4": 0,
        "is_5in7": 0,
        "games_last_4d": 0,
        "games_last_7d": 0,
        "travel_miles": 0.0,
        "avg_leg_miles": 0.0,
    }
    for col, default_val in default_cols.items():
        if col not in df.columns:
            print(f"[warn] missing {col} in per_game_dataset; filling with {default_val}")
            df[col] = default_val

    feature_cols = [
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

    print("Feature columns used:", feature_cols)
    print("rows:", len(df))
    print("positive labels:", df["y_injured_any"].sum())

    return df, feature_cols


def main():
    df, feature_cols = load_per_game()

    X = df[feature_cols].values
    y = df["y_injured_any"].values

    # Simple random split at game-level (note: season-level leakage is possible;
    # later we can do group splits by player/season if we want to be stricter)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # XGBoost classifier (similar spirit to your season-level tuned model, but simpler)
    clf = XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        max_depth=3,
        learning_rate=0.05,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method="hist",
        random_state=42,
        n_jobs=4,
    )

    clf.fit(X_train, y_train)
    proba_test = clf.predict_proba(X_test)[:, 1]
    preds_test = (proba_test >= 0.5).astype(int)

    auc = roc_auc_score(y_test, proba_test)
    print("\n=== Per-game XGBoost baseline ===")
    print(f"AUC: {auc:.3f}\n")
    print(classification_report(y_test, preds_test, digits=3))

    # Feature importances
    importances = clf.feature_importances_
    fi = (
        pd.Series(importances, index=feature_cols)
        .sort_values(ascending=False)
    )
    print("\nXGBoost feature importances:")
    print(fi.to_string())


if __name__ == "__main__":
    main()
