"""
baseline_xgboost_per_game_next7_by_position_models.py

Per-game, next-7-day injury prediction, with:
- ALL players model
- Position cluster models (guards / wings / bigs)
- Class-imbalance handling via scale_pos_weight
- Automatic threshold search (max F1, max recall, max balanced accuracy)
"""

import os
import sys
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
)

from xgboost import XGBClassifier

# --- bootstrap repo root & utils import ---
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
SRC_PATH = os.path.join(ROOT, "2_data_preparation", "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from injury_risk.utils import path, PROCESSED  # noqa: E402


def load_per_game_next7():
    """
    Load per_game_next7 dataset and prepare features/clusters.

    Expected file: 1_datasets/processed/per_game_next7.parquet

    Columns used (if present):
        person_id, season, date, team, opp, home_away,
        is_b2b, is_3in4, is_5in7, games_last_4d, games_last_7d,
        travel_miles, avg_leg_miles,
        height_in, weight_lb, age, experience,
        bmi_like, height_x_weight,
        age_sq, experience_sq,
        prior_injured_any_1y, prior_injury_events_1y,
        prior_injured_any_3y, prior_injury_events_3y,
        prior_injury_count_career,
        fatigue4_x_prior_count, fatigue7_x_prior_count,
        b2b_x_prior1y, threein4_x_prior1y, fivein7_x_prior1y,
        travel_x_prior_count, travel_x_prior1y,
        log_travel_miles, log_avg_leg_miles,
        age_x_games4d, age_x_games7d,
        weight_x_games4d, weight_x_games7d,
        y_injured_next7,
        position_main, pos_bucket,
        is_guard_cluster, is_wing_cluster, is_forward_cluster, is_big_cluster
    """
    fp = path(PROCESSED, "per_game_next7.parquet")
    print(f"[load] per-game next7 from {fp}")
    df = pd.read_parquet(fp)

    print(f"[load] shape: {df.shape}")
    print(f"[load] columns: {list(df.columns)}")

    # Keys & basic types
    if "season" in df.columns:
        df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
    if "person_id" in df.columns:
        df["person_id"] = pd.to_numeric(df["person_id"], errors="coerce").astype("Int64")

    # Date
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Home / away flags
    if "home_away" in df.columns:
        df["is_home"] = (df["home_away"] == "H").astype(int)
        df["is_away"] = (df["home_away"] == "A").astype(int)
    else:
        df["is_home"] = 0
        df["is_away"] = 0

    # Ensure schedule-load columns exist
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
            print(f"[load] WARNING: missing {col}, filling with {default_val}")
            df[col] = default_val

    # Ensure player physical columns
    phys_defaults = {
        "height_in": np.nan,
        "weight_lb": np.nan,
        "age": np.nan,
        "experience": np.nan,
        "bmi_like": np.nan,
        "height_x_weight": np.nan,
        "age_sq": np.nan,
        "experience_sq": np.nan,
    }
    for col, default_val in phys_defaults.items():
        if col not in df.columns:
            print(f"[load] WARNING: missing {col}, filling with {default_val}")
            df[col] = default_val

    # Prior injury features
    prior_defaults = {
        "prior_injured_any_1y": 0,
        "prior_injury_events_1y": 0,
        "prior_injured_any_3y": 0,
        "prior_injury_events_3y": 0,
        "prior_injury_count_career": 0,
    }
    for col, default_val in prior_defaults.items():
        if col not in df.columns:
            print(f"[load] WARNING: missing {col}, filling with {default_val}")
            df[col] = default_val

    # Fatigue x prior interactions
    inter_defaults = {
        "fatigue4_x_prior_count": 0.0,
        "fatigue7_x_prior_count": 0.0,
        "b2b_x_prior1y": 0.0,
        "threein4_x_prior1y": 0.0,
        "fivein7_x_prior1y": 0.0,
        "travel_x_prior_count": 0.0,
        "travel_x_prior1y": 0.0,
        "log_travel_miles": 0.0,
        "log_avg_leg_miles": 0.0,
        "age_x_games4d": 0.0,
        "age_x_games7d": 0.0,
        "weight_x_games4d": 0.0,
        "weight_x_games7d": 0.0,
    }
    for col, default_val in inter_defaults.items():
        if col not in df.columns:
            print(f"[load] WARNING: missing {col}, filling with {default_val}")
            df[col] = default_val

    # Position clusters
    for flag_col in ["is_guard_cluster", "is_wing_cluster", "is_big_cluster"]:
        if flag_col not in df.columns:
            df[flag_col] = 0

    # Quick sanity on label
    label_col = "y_injured_next7"
    if label_col not in df.columns:
        raise RuntimeError(f"[load] missing label column '{label_col}'")
    df = df.dropna(subset=[label_col]).copy()
    df[label_col] = df[label_col].astype(int)

    # Count position cluster rows
    print("[load] position cluster counts (rows with flag==1):")
    pos_counts = {
        "is_guard": int(df["is_guard_cluster"].sum()),
        "is_wing": int(df["is_wing_cluster"].sum()),
        "is_big": int(df["is_big_cluster"].sum()),
    }
    print(pd.DataFrame.from_dict(pos_counts, orient="index", columns=["count"]))

    # Final feature list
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
        "height_in",
        "weight_lb",
        "age",
        "experience",
        "bmi_like",
        "height_x_weight",
        "age_sq",
        "experience_sq",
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
        "log_travel_miles",
        "log_avg_leg_miles",
        "age_x_games4d",
        "age_x_games7d",
        "weight_x_games4d",
        "weight_x_games7d",
    ]

    # Keep only columns that exist
    feature_cols = [c for c in feature_cols if c in df.columns]

    print("Feature columns used:", feature_cols)
    print("Total rows:", len(df))
    print("Positive labels:", df[label_col].sum())

    return df, feature_cols, label_col


def compute_metrics_at_threshold(y_true, proba, thr: float):
    """
    Compute a set of metrics at a given probability threshold.
    Handles edge cases (no positives predicted) with zero_division=0.
    """
    preds = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()

    acc = accuracy_score(y_true, preds)
    prec = precision_score(y_true, preds, zero_division=0)
    rec = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, preds)

    return {
        "threshold": thr,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "balanced_accuracy": bal_acc,
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
    }


def sweep_thresholds(y_true, proba, name: str, thresholds=None):
    """
    Sweep over thresholds and:
    - print metrics table
    - return best thresholds by F1, recall, balanced accuracy
    """
    if thresholds is None:
        # Focus on lower thresholds to catch more positives
        thresholds = np.linspace(0.05, 0.5, 10)

    rows = []
    for thr in thresholds:
        rows.append(compute_metrics_at_threshold(y_true, proba, thr))

    df_thr = pd.DataFrame(rows)
    print(f"\n[{name}] Threshold sweep:")
    print(
        df_thr[
            [
                "threshold",
                "accuracy",
                "precision",
                "recall",
                "f1",
                "balanced_accuracy",
                "tp",
                "fp",
                "fn",
                "tn",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )

    # find best thresholds
    best_f1_row = df_thr.loc[df_thr["f1"].idxmax()]
    best_rec_row = df_thr.loc[df_thr["recall"].idxmax()]
    best_bal_row = df_thr.loc[df_thr["balanced_accuracy"].idxmax()]

    print(f"\n[{name}] Best thresholds:")
    print(
        f"  · max F1: thr={best_f1_row['threshold']:.3f}, "
        f"F1={best_f1_row['f1']:.3f}, "
        f"recall={best_f1_row['recall']:.3f}, "
        f"precision={best_f1_row['precision']:.3f}"
    )
    print(
        f"  · max recall: thr={best_rec_row['threshold']:.3f}, "
        f"recall={best_rec_row['recall']:.3f}, "
        f"F1={best_rec_row['f1']:.3f}, "
        f"precision={best_rec_row['precision']:.3f}"
    )
    print(
        f"  · max balanced_accuracy: thr={best_bal_row['threshold']:.3f}, "
        f"bal_acc={best_bal_row['balanced_accuracy']:.3f}, "
        f"recall={best_bal_row['recall']:.3f}, "
        f"precision={best_bal_row['precision']:.3f}"
    )

    return {
        "best_f1": float(best_f1_row["threshold"]),
        "best_recall": float(best_rec_row["threshold"]),
        "best_bal_acc": float(best_bal_row["threshold"]),
    }


def train_xgb_for_subset(df, feature_cols, label_col, name: str):
    """
    Train an XGBoost model on a subset of the data (ALL, guards, wings, bigs),
    with:
      - scale_pos_weight to handle class imbalance
      - threshold sweep for F1 / recall / balanced accuracy
    """
    df = df.copy()
    # Keep only rows with non-missing label
    df = df.dropna(subset=[label_col])

    X = df[feature_cols].copy()

    # Make sure all features are numeric and no NaNs (XGBoost hates pandas NAType)
    for c in feature_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.fillna(0.0)

    y = df[label_col].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X.values,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # --- class imbalance handling ---
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    if n_pos == 0:
        print(f"[{name}] WARNING: no positives in training set; skipping.")
        return
    pos_weight = n_neg / n_pos
    print(f"[{name}] class balance: n_neg={n_neg}, n_pos={n_pos}, scale_pos_weight={pos_weight:.3f}")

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
        scale_pos_weight=pos_weight,
    )

    clf.fit(X_train, y_train)
    proba_test = clf.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, proba_test)
    print(f"\n=== [{name}] Per-game next7 XGBoost ===")
    print(f"AUC: {auc:.3f}\n")

    # Threshold sweep
    thr_results = sweep_thresholds(y_test, proba_test, name=name)

    # Evaluate at best F1 threshold (primary choice)
    thr_f1 = thr_results["best_f1"]
    preds_f1 = (proba_test >= thr_f1).astype(int)
    print(f"\n[{name}] Classification report at best F1 threshold = {thr_f1:.3f}:")
    print(classification_report(y_test, preds_f1, digits=3))

    # Feature importances
    importances = clf.feature_importances_
    fi = pd.Series(importances, index=feature_cols).sort_values(ascending=False)
    print(f"\n[{name}] XGBoost feature importances:")
    print(fi.to_string())


def main():
    df, feature_cols, label_col = load_per_game_next7()

    # ALL players
    train_xgb_for_subset(df, feature_cols, label_col, name="ALL_PLAYERS")

    # Guards
    guards = df[df["is_guard_cluster"] == 1].copy()
    if len(guards) > 0:
        train_xgb_for_subset(guards, feature_cols, label_col, name="GUARDS")
    else:
        print("[GUARDS] no rows with is_guard_cluster == 1")

    # Wings
    wings = df[df["is_wing_cluster"] == 1].copy()
    if len(wings) > 0:
        train_xgb_for_subset(wings, feature_cols, label_col, name="WINGS")
    else:
        print("[WINGS] no rows with is_wing_cluster == 1")

    # Bigs
    bigs = df[df["is_big_cluster"] == 1].copy()
    if len(bigs) > 0:
        train_xgb_for_subset(bigs, feature_cols, label_col, name="BIGS")
    else:
        print("[BIGS] no rows with is_big_cluster == 1")


if __name__ == "__main__":
    main()