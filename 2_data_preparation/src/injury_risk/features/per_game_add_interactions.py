# 2_data_preparation/src/injury_risk/features/per_game_add_interactions.py

import os
import sys
import numpy as np
import pandas as pd

# Bootstrap so we can run via "python per_game_add_interactions.py"
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
print("[per_game_add_interactions] module loaded", flush=True)

from injury_risk.utils import path, PROCESSED


def safe_has_cols(df: pd.DataFrame, cols):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"[per_game_add_interactions] WARNING: missing columns {missing} – related interactions skipped.")
        return False
    return True


def run() -> str:
    fp = path(PROCESSED, "per_game_dataset.parquet")
    print(f"[per_game_add_interactions] loading base per_game_dataset from {fp} ...", flush=True)
    df = pd.read_parquet(fp)
    print(f"[per_game_add_interactions] base shape: {df.shape}", flush=True)
    print(f"[per_game_add_interactions] columns: {list(df.columns)}", flush=True)

    # ------------------------------------------------------------------
    # 1) Workload × prior injury history
    # ------------------------------------------------------------------
    if safe_has_cols(
        df,
        ["games_last_4d", "games_last_7d", "is_b2b", "is_3in4", "is_5in7",
         "prior_injury_count_career", "prior_injured_any_1y"],
    ):
        g4 = df["games_last_4d"].fillna(0)
        g7 = df["games_last_7d"].fillna(0)
        prior_count = df["prior_injury_count_career"].fillna(0)
        prior_any1y = df["prior_injured_any_1y"].fillna(0)

        # Short-term fatigue × chronic fragility
        df["fatigue4_x_prior_count"] = g4 * prior_count
        df["fatigue7_x_prior_count"] = g7 * prior_count

        # Acute schedule stress × recent injury flag
        df["b2b_x_prior1y"] = df["is_b2b"].fillna(0) * prior_any1y
        df["threein4_x_prior1y"] = df["is_3in4"].fillna(0) * prior_any1y
        df["fivein7_x_prior1y"] = df["is_5in7"].fillna(0) * prior_any1y

    # ------------------------------------------------------------------
    # 2) Travel × prior injury
    # ------------------------------------------------------------------
    if safe_has_cols(df, ["travel_miles", "prior_injury_count_career", "prior_injured_any_1y"]):
        travel = df["travel_miles"].fillna(0)
        prior_count = df["prior_injury_count_career"].fillna(0)
        prior_any1y = df["prior_injured_any_1y"].fillna(0)

        df["travel_x_prior_count"] = travel * prior_count
        df["travel_x_prior1y"] = travel * prior_any1y

    # ------------------------------------------------------------------
    # 3) Age / weight × current workload
    # ------------------------------------------------------------------
    if safe_has_cols(df, ["age", "weight_lb", "games_last_4d", "games_last_7d"]):
        age = df["age"].fillna(0)
        w = df["weight_lb"].fillna(0)
        g4 = df["games_last_4d"].fillna(0)
        g7 = df["games_last_7d"].fillna(0)

        df["age_x_games4d"] = age * g4
        df["age_x_games7d"] = age * g7
        df["weight_x_games4d"] = w * g4
        df["weight_x_games7d"] = w * g7

    # ------------------------------------------------------------------
    # 4) Non-linear transforms (squares & logs)
    # ------------------------------------------------------------------
    # Age & experience squared
    if "age" in df.columns:
        df["age_sq"] = df["age"].astype(float).pow(2)
    if "experience" in df.columns:
        df["experience_sq"] = df["experience"].astype(float).pow(2)

    # log(1 + travel_miles), log(1 + avg_leg_miles)
    if "travel_miles" in df.columns:
        df["log_travel_miles"] = np.log1p(df["travel_miles"].fillna(0).astype(float))
    if "avg_leg_miles" in df.columns:
        df["log_avg_leg_miles"] = np.log1p(df["avg_leg_miles"].fillna(0).astype(float))

    # ------------------------------------------------------------------
    # 5) Simple "BMI-like" and height×weight
    # ------------------------------------------------------------------
    if safe_has_cols(df, ["height_in", "weight_lb"]):
        h = df["height_in"].astype(float)
        w = df["weight_lb"].astype(float)

        # avoid division by zero
        df["bmi_like"] = w / (h.pow(2).replace(0, np.nan))
        df["height_x_weight"] = h * w

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    out_fp = fp  # overwrite the same per_game_dataset
    df.to_parquet(out_fp, index=False)
    print(f"[per_game_add_interactions] wrote enriched per_game_dataset to {out_fp} rows={len(df):,}", flush=True)

    # Show non-null rate for new interaction features
    new_cols = [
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
    present = [c for c in new_cols if c in df.columns]
    nn = df[present].notna().mean().sort_values(ascending=False)
    print("[per_game_add_interactions] non-null rates for new features:")
    for col, val in nn.items():
        print(f"  {col}: {val:.3f}")

    return out_fp


if __name__ == "__main__":
    run()