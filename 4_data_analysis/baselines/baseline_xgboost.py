import os
import sys
from typing import List, Dict, Any

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

from xgboost import XGBClassifier

# --- make sure we can import injury_risk.utils ---
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))  # repo root
SRC_PATH = os.path.join(ROOT, "2_data_preparation", "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from injury_risk.utils import path, PROCESSED  # noqa: E402


# ---------------------------
# 1. DATA LOADING + FEATURES
# ---------------------------

def load_and_build_features() -> (pd.DataFrame, List[str]):
    """Load all feature tables, merge, and add interaction / non-linear terms."""

    # --- base labels ---
    labels = pd.read_parquet(path(PROCESSED, "labels_player_season.parquet"))
    # keep only columns we need + y
    if "y_injured_any" not in labels.columns:
        raise RuntimeError("labels_player_season.parquet has no 'y_injured_any' column")

    # --- schedule-level features ---
    sch = pd.read_parquet(path(PROCESSED, "features_schedule_team_level.parquet"))

    # --- physical features ---
    phys = pd.read_parquet(path(PROCESSED, "features_player_physical.parquet"))

    # --- prior injury features (including cluster priors) ---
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

    # --------------------
    # base feature columns (from previous steps)
    # --------------------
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

    # --------------------
    # new: injury-type cluster prior columns
    # --------------------
    cluster_cols = [
        # Lower extremity – soft tissue
        "prior_LE_ST_events_1y",
        "prior_LE_ST_events_3y",
        "prior_LE_ST_events_career",
        # Lower extremity – joint/bone
        "prior_LE_JB_events_1y",
        "prior_LE_JB_events_3y",
        "prior_LE_JB_events_career",
        # Upper body
        "prior_UB_events_1y",
        "prior_UB_events_3y",
        "prior_UB_events_career",
        # Concussion / brain
        "prior_CB_events_1y",
        "prior_CB_events_3y",
        "prior_CB_events_career",
        # Core / illness / other internal
        "prior_CI_events_1y",
        "prior_CI_events_3y",
        "prior_CI_events_career",
    ]

    all_base = base_cols + cluster_cols

    # if any missing, create as zeros
    for c in all_base:
        if c not in df.columns:
            df[c] = 0.0

    # explicitly coerce all base+cluster columns to numeric
    for c in all_base:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # --------------------
    # interaction / non-linear features (Step 1)
    # --------------------
    eps = 1e-6  # protect against division by zero

    # BMI-like feature (just a scaled frame proxy)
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
    feature_cols = all_base + [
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

    # keep only existing columns (defensive)
    feature_cols = [c for c in feature_cols if c in df.columns]

    # fill missing with 0
    df[feature_cols] = df[feature_cols].fillna(0.0)

    print("Feature columns used:", feature_cols)
    print("rows:", len(df))
    print("positive labels:", df["y_injured_any"].sum())
    return df, feature_cols


# ---------------------------
# 2. SIMPLE MANUAL TUNING
# ---------------------------

def manual_xgb_tuning(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Small manual grid search over a few XGBoost hyperparameters using
    a train/validation split and AUC as metric.
    """

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        stratify=y_train,
        random_state=random_state,
    )

    # modest grid to keep runtime reasonable
    param_grid = {
        "max_depth": [3, 4],
        "learning_rate": [0.05, 0.1],
        "n_estimators": [300, 500],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }

    combos: List[Dict[str, Any]] = []
    for md in param_grid["max_depth"]:
        for lr in param_grid["learning_rate"]:
            for ne in param_grid["n_estimators"]:
                for ss in param_grid["subsample"]:
                    for cs in param_grid["colsample_bytree"]:
                        combos.append(
                            dict(
                                max_depth=md,
                                learning_rate=lr,
                                n_estimators=ne,
                                subsample=ss,
                                colsample_bytree=cs,
                            )
                        )

    best_auc = -np.inf
    best_params: Dict[str, Any] = {}

    print(f"\n[ tuning ] trying {len(combos)} parameter combinations...\n")
    for i, params in enumerate(combos, start=1):
        clf = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=random_state,
            tree_method="hist",  # fast on CPU
            **params,
        )

        clf.fit(X_tr, y_tr)
        proba_val = clf.predict_proba(X_val)[:, 1]
        auc_val = roc_auc_score(y_val, proba_val)

        print(
            f"  [{i:02d}/{len(combos)}] "
            f"md={params['max_depth']}, lr={params['learning_rate']}, "
            f"n_est={params['n_estimators']}, subsample={params['subsample']}, "
            f"colsample={params['colsample_bytree']}  -> AUC_val={auc_val:.3f}"
        )

        if auc_val > best_auc:
            best_auc = auc_val
            best_params = params.copy()

    print("\n[ tuning ] best params (by validation AUC):")
    print(best_params)
    print(f"[ tuning ] best validation AUC: {best_auc:.3f}\n")
    return best_params


# ---------------------------
# 3. MAIN TRAIN + EVAL
# ---------------------------

def main():
    df, feature_cols = load_and_build_features()

    X = df[feature_cols].values
    y = df["y_injured_any"].values

    # outer train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    # ---- Step 2: tune XGBoost on the training set ----
    best_params = manual_xgb_tuning(X_train, y_train, random_state=42)

    # ---- Train final model with best params on full training set ----
    clf = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42,
        tree_method="hist",
        **best_params,
    )
    clf.fit(X_train, y_train)

    proba_test = clf.predict_proba(X_test)[:, 1]
    preds_test = (proba_test >= 0.5).astype(int)

    auc_test = roc_auc_score(y_test, proba_test)
    print("\n=== Final Test Performance (XGBoost tuned) ===")
    print(f"AUC: {auc_test:.3f}\n")
    print(classification_report(y_test, preds_test, digits=3))

    # Feature importances
    importances = clf.feature_importances_
    imp_series = pd.Series(importances, index=feature_cols).sort_values(ascending=False)

    print("\nXGBoost feature importances (top 25):")
    top_k = min(25, len(imp_series))
    print(imp_series.head(top_k).to_string())


if __name__ == "__main__":
    main()
