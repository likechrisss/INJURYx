# 4_data_analysis/baselines/export_final_xgboost_season_model.py

import os
import sys
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from joblib import dump as joblib_dump

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report

from xgboost import XGBClassifier

# --- repo root & utils import ---
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))  # repo root
SRC_PATH = os.path.join(ROOT, "2_data_preparation", "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from injury_risk.utils import path, PROCESSED  # noqa: E402


# ---------------------------
# 1. DATA LOADING + FEATURES
# ---------------------------

def load_full_features() -> (pd.DataFrame, List[str]):
    """
    Load the season-level full feature table and select the SAME feature set
    used in baseline_xgboost and baseline_xgboost_calibrated after adding
    injury-type cluster priors + interactions.
    """

    fp = path(PROCESSED, "full_features_for_model.parquet")
    print(f"[load] {fp}")
    df = pd.read_parquet(fp)

    if "y_injured_any" not in df.columns:
        raise RuntimeError("full_features_for_model.parquet has no 'y_injured_any' column")

    # Exact feature set (copied from calibrated script run)
    feature_cols = [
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
        # injury-type cluster priors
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
        # engineered features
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

    # keep only those that actually exist (defensive)
    feature_cols = [c for c in feature_cols if c in df.columns]

    # basic cleaning
    df = df.dropna(subset=["y_injured_any"]).copy()
    df["y_injured_any"] = df["y_injured_any"].astype(int)

    # fill NAs in features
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
            tree_method="hist",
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
# 3. TRAIN, EVAL, EXPORT
# ---------------------------

def main():
    df, feature_cols = load_full_features()

    X = df[feature_cols].values
    y = df["y_injured_any"].values

    # outer train/test split just for final reporting
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    # ---- Tune on training set ----
    best_params = manual_xgb_tuning(X_train, y_train, random_state=42)

    # ---- Train model on training set and evaluate on test set ----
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
    print("\n=== Final Test Performance (XGBoost tuned, season-level) ===")
    print(f"AUC: {auc_test:.3f}\n")
    print(classification_report(y_test, preds_test, digits=3))

    # ---- Refit on ALL DATA for export ----
    print("\n[train] refitting best model on ALL data for export...")
    final_clf = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=42,
        tree_method="hist",
        **best_params,
    )
    final_clf.fit(X, y)

    # ---------------------------
    #  EXPORT ARTIFACTS
    # ---------------------------
    model_dir = os.path.join(ROOT, "4_data_analysis", "models")
    os.makedirs(model_dir, exist_ok=True)

    # 1) XGBoost native JSON
    json_path = os.path.join(model_dir, "xgb_season_injury_risk.json")
    final_clf.save_model(json_path)

    # 2) joblib with model + feature list (easy Python reload)
    pkl_path = os.path.join(model_dir, "xgb_season_injury_risk.pkl")
    joblib_dump(
        {
            "model": final_clf,
            "feature_cols": feature_cols,
            "best_params": best_params,
            "auc_test_reference": float(auc_test),
        },
        pkl_path,
    )

    # 3) plain-text feature list
    feat_txt_path = os.path.join(model_dir, "xgb_season_feature_cols.txt")
    with open(feat_txt_path, "w", encoding="utf-8") as f:
        for c in feature_cols:
            f.write(c + "\n")

    print("\n[export] saved artifacts:")
    print(f"  · XGBoost JSON model : {json_path}")
    print(f"  · Joblib model bundle: {pkl_path}")
    print(f"  · Feature list       : {feat_txt_path}")
    print(f"\n[export] rows used for training: {len(df)}, positives: {df['y_injured_any'].sum()}")


if __name__ == "__main__":
    main()
