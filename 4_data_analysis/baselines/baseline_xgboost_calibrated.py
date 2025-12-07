# 4_data_analysis/baselines/baseline_xgboost_calibrated.py

import os
import sys
from typing import List, Dict, Any

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    brier_score_loss,
)
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

# --- bootstrapping repo root so we can import injury_risk.utils ---
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))  # repo root
SRC_PATH = os.path.join(ROOT, "2_data_preparation", "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from injury_risk.utils import path, PROCESSED  # noqa: E402


# --------------------------------------------------------
# 1. DATA LOADING + FEATURE BUILDING (same as tuned model)
# --------------------------------------------------------

def load_and_build_features() -> (pd.DataFrame, List[str]):
    """
    Load labels + schedule + physical + prior injury features (including
    injury-type cluster priors), build interaction / nonlinear features, and
    return df + feature column list.
    """

    # --- base labels ---
    labels = pd.read_parquet(path(PROCESSED, "labels_player_season.parquet"))
    if "y_injured_any" not in labels.columns:
        raise RuntimeError("labels_player_season.parquet has no 'y_injured_any' column")

    # --- schedule-level features ---
    sch = pd.read_parquet(path(PROCESSED, "features_schedule_team_level.parquet"))

    # --- physical features ---
    phys = pd.read_parquet(path(PROCESSED, "features_player_physical.parquet"))

    # --- prior injury features (now includes cluster priors) ---
    prior = pd.read_parquet(path(PROCESSED, "features_prior_injuries.parquet"))

    key = ["person_id", "season"]

    # merge everything
    df = (
        labels[key + ["y_injured_any"]]
        .merge(sch, on=key, how="left")
        .merge(phys, on=key, how="left")
        .merge(prior, on=key, how="left")
    )

    # ensure target is int
    df = df.dropna(subset=["y_injured_any"]).copy()
    df["y_injured_any"] = df["y_injured_any"].astype(int)

    # ---- base feature columns (season/workload + physical + generic priors) ----
    base_cols = [
        "games",
        "b2b",
        "three_in_four",
        "five_in_seven",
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
    ]

    for c in base_cols:
        if c not in df.columns:
            df[c] = 0.0

    # ---- injury-type cluster prior features ----
    # These are created by prior_injuries.py when it joins injuries_with_type_clusters
    cluster_cols = [
        "prior_LE_ST_events_1y",
        "prior_LE_ST_events_3y",
        "prior_LE_ST_events_career",
        "prior_LE_JB_events_1y",
        "prior_LE_JB_events_3y",
        "prior_LE_JB_events_career",
        "prior_UB_events_1y",
        "prior_UB_events_3y",
        "prior_UB_events_career",
        "prior_CB_events_1y",
        "prior_CB_events_3y",
        "prior_CB_events_career",
        "prior_CI_events_1y",
        "prior_CI_events_3y",
        "prior_CI_events_career",
    ]
    # if any are missing (e.g. edge case), create as zeros
    for c in cluster_cols:
        if c not in df.columns:
            df[c] = 0.0

    # --------------------
    # interaction / non-linear features
    # --------------------
    eps = 1e-6

    # BMI-like feature
    df["bmi_like"] = df["weight_lb"] / ((df["height_in"] ** 2) + eps)

    # combined size
    df["height_x_weight"] = df["height_in"] * df["weight_lb"]

    # workload × congestion
    df["games_x_b2b"] = df["games"] * df["b2b"]
    df["games_x_three_in_four"] = df["games"] * df["three_in_four"]
    df["games_x_travel"] = df["games"] * df["travel_miles"]

    # travel normalized
    df["travel_per_game"] = df["travel_miles"] / (df["games"] + eps)

    # prior injury × schedule
    df["prior1y_x_games"] = df["prior_injured_any_1y"] * df["games"]
    df["prior1y_x_travel"] = df["prior_injured_any_1y"] * df["travel_miles"]
    df["prior3y_x_games"] = df["prior_injured_any_3y"] * df["games"]

    # non-linear age / experience
    df["age_sq"] = df["age"] ** 2
    df["experience_sq"] = df["experience"] ** 2

    # log-transformed travel
    df["log_travel_miles"] = np.log1p(df["travel_miles"])
    df["log_avg_leg_miles"] = np.log1p(df["avg_leg_miles"])

    # final feature list
    feature_cols = (
        base_cols
        + cluster_cols
        + [
            "bmi_like",
            "height_x_weight",
            "games_x_b2b",
            "games_x_three_in_four",
            "games_x_travel",
            "travel_per_game",
            "prior1y_x_games",
            "prior1y_x_travel",
            "prior3y_x_games",
            "age_sq",
            "experience_sq",
            "log_travel_miles",
            "log_avg_leg_miles",
        ]
    )

    # keep only existing columns (defensive)
    feature_cols = [c for c in feature_cols if c in df.columns]

    # fill missing with 0
    df[feature_cols] = df[feature_cols].fillna(0.0)

    print("Feature columns used:", feature_cols)
    print("rows:", len(df))
    print("positive labels:", df["y_injured_any"].sum())
    return df, feature_cols


# --------------------------------------------------------
# 2. CALIBRATION HELPERS
# --------------------------------------------------------

def decile_calibration_table(y_true: np.ndarray, y_pred: np.ndarray, n_bins: int = 8) -> pd.DataFrame:
    """Return a small table with mean_pred / frac_positive by prediction bins."""
    df_cal = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    # quantile bins; duplicates='drop' handles degenerate distributions
    df_cal["bin"] = pd.qcut(df_cal["y_pred"], q=n_bins, duplicates="drop")
    gb = df_cal.groupby("bin", observed=True)
    out = gb.agg(
        mean_pred=("y_pred", "mean"),
        frac_positive=("y_true", "mean"),
        count=("y_true", "size"),
    ).reset_index()
    return out


def print_decile_table(name: str, y_true: np.ndarray, y_pred: np.ndarray):
    brier = brier_score_loss(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred)
    print(f"\n=== {name} ===")
    print(f"AUC:   {auc:.3f}")
    print(f"Brier: {brier:.4f}\n")
    print("Decile calibration (mean_pred vs frac_positive):")
    table = decile_calibration_table(y_true, y_pred, n_bins=8)
    print(table.to_string(index=False))


# --------------------------------------------------------
# 3. MAIN: TRAIN BASE + CALIBRATED MODELS
# --------------------------------------------------------

def main():
    df, feature_cols = load_and_build_features()

    X = df[feature_cols].values
    y = df["y_injured_any"].values

    # train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    # base XGBoost (you can optionally align these params with your tuned model)
    base_params: Dict[str, Any] = dict(
        max_depth=3,
        learning_rate=0.05,
        n_estimators=300,
        subsample=0.8,
        colsample_bytree=0.8,
    )

    base_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        **base_params,
    )

    # ------------------
    # Uncalibrated model
    # ------------------
    base_model.fit(X_train, y_train)
    proba_test_uncal = base_model.predict_proba(X_test)[:, 1]
    preds_test_uncal = (proba_test_uncal >= 0.5).astype(int)

    print("\n=== Uncalibrated XGBoost ===")
    print(f"AUC: {roc_auc_score(y_test, proba_test_uncal):.3f}\n")
    print(classification_report(y_test, preds_test_uncal, digits=3))

    print_decile_table("Uncalibrated", y_test, proba_test_uncal)

    # ------------------
    # Platt (sigmoid) calibration
    # ------------------
    platt_model = CalibratedClassifierCV(
        estimator=XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            **base_params,
        ),
        method="sigmoid",
        cv=5,  # cross-validated calibration on training data
    )
    platt_model.fit(X_train, y_train)
    proba_test_platt = platt_model.predict_proba(X_test)[:, 1]
    preds_test_platt = (proba_test_platt >= 0.5).astype(int)

    print_decile_table("Platt (sigmoid)", y_test, proba_test_platt)

    print("\nClassification report (Platt, threshold=0.5):")
    print(classification_report(y_test, preds_test_platt, digits=3))

    # ------------------
    # Isotonic calibration
    # ------------------
    iso_model = CalibratedClassifierCV(
        estimator=XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            **base_params,
        ),
        method="isotonic",
        cv=5,
    )
    iso_model.fit(X_train, y_train)
    proba_test_iso = iso_model.predict_proba(X_test)[:, 1]
    preds_test_iso = (proba_test_iso >= 0.5).astype(int)

    print_decile_table("Isotonic", y_test, proba_test_iso)

    print("\nClassification report (Isotonic, threshold=0.5):")
    print(classification_report(y_test, preds_test_iso, digits=3))

    # ------------------
    # Summary
    # ------------------
    brier_uncal = brier_score_loss(y_test, proba_test_uncal)
    brier_platt = brier_score_loss(y_test, proba_test_platt)
    brier_iso = brier_score_loss(y_test, proba_test_iso)

    auc_uncal = roc_auc_score(y_test, proba_test_uncal)
    auc_platt = roc_auc_score(y_test, proba_test_platt)
    auc_iso = roc_auc_score(y_test, proba_test_iso)

    print("\n=== Summary (AUC / Brier) ===")
    print(f"Uncalibrated: AUC={auc_uncal:.3f}, Brier={brier_uncal:.4f}")
    print(f"Platt       : AUC={auc_platt:.3f}, Brier={brier_platt:.4f}")
    print(f"Isotonic    : AUC={auc_iso:.3f}, Brier={brier_iso:.4f}")

    # pick best by Brier
    scores = {
        "Uncalibrated": brier_uncal,
        "Platt": brier_platt,
        "Isotonic": brier_iso,
    }
    best_name = min(scores, key=scores.get)
    best_auc = {"Uncalibrated": auc_uncal, "Platt": auc_platt, "Isotonic": auc_iso}[best_name]

    print(f"\n>>> Best calibration by Brier score: {best_name} (AUC={best_auc:.3f}, Brier={scores[best_name]:.4f})")


if __name__ == "__main__":
    main()
