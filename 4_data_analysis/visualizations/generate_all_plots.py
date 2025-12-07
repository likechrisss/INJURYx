"""
generate_all_plots.py

Master script to generate all figures for the INJURYx project.

Outputs PNGs into: 4_data_analysis/visualizations/
"""

import os
import sys
from typing import Tuple, List

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    RocCurveDisplay,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------
# 0. Repo bootstrap and utils
# ---------------------------------------------------------------------

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
SRC_PATH = os.path.join(ROOT, "2_data_preparation", "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from injury_risk.utils import path, PROCESSED  # noqa: E402


def get_output_dir() -> str:
    out_dir = os.path.join(ROOT, "4_data_analysis", "visualizations")
    os.makedirs(out_dir, exist_ok=True)
    print(f"[viz] output directory: {out_dir}")
    return out_dir


# ---------------------------------------------------------------------
# 1. Season-level data / model loading
# ---------------------------------------------------------------------

def load_full_features() -> pd.DataFrame:
    fp = path(PROCESSED, "full_features_for_model.parquet")
    print(f"[load] full_features_for_model: {fp}")
    df = pd.read_parquet(fp)

    if "y_injured_any" not in df.columns:
        raise RuntimeError("full_features_for_model must include 'y_injured_any'")

    # basic cleaning
    df = df.dropna(subset=["y_injured_any"]).copy()
    df["y_injured_any"] = df["y_injured_any"].astype(int)
    return df


def load_season_model_bundle():
    models_dir = os.path.join(ROOT, "4_data_analysis", "models")
    bundle_fp = os.path.join(models_dir, "xgb_season_injury_risk.pkl")
    print(f"[load] season model bundle: {bundle_fp}")
    bundle = joblib.load(bundle_fp)
    return bundle


# ---------------------------------------------------------------------
# 2. Simple season-level descriptive plots
# ---------------------------------------------------------------------

def plot_season_injury_rate(df: pd.DataFrame, out_dir: str) -> None:
    # assume we have "season" and "y_injured_any"
    tmp = (
        df.groupby("season", dropna=False)["y_injured_any"]
        .agg(["mean", "count"])
        .reset_index()
    )
    plt.figure(figsize=(8, 4))
    plt.plot(tmp["season"], tmp["mean"], marker="o")
    plt.xlabel("Season")
    plt.ylabel("Proportion with any injury")
    plt.title("Season-level injury rate")
    plt.grid(True, linestyle="--", linewidth=0.5)

    fn = os.path.join(out_dir, "season_injury_rate.png")
    plt.tight_layout()
    plt.savefig(fn, dpi=150)
    plt.close()
    print(f"[viz] saved {fn}")


def plot_prior_injury_cluster_totals_1y(df: pd.DataFrame, out_dir: str) -> None:
    """
    Bar chart for total prior cluster events (1y) across all players/seasons.
    Only plots columns that exist.
    """
    cluster_1y_cols = [
        "prior_LE_ST_events_1y",
        "prior_LE_JB_events_1y",
        "prior_UB_events_1y",
        "prior_CB_events_1y",
        "prior_CI_events_1y",
    ]
    cluster_1y_cols = [c for c in cluster_1y_cols if c in df.columns]
    if not cluster_1y_cols:
        return

    totals = df[cluster_1y_cols].sum().sort_values(ascending=False)

    plt.figure(figsize=(8, 4))
    plt.bar(totals.index, totals.values)
    plt.ylabel("Total prior events (1-year window)")
    plt.title("Total prior injury events by cluster (1-year)")
    plt.xticks(rotation=30, ha="right")
    plt.grid(True, axis="y", linestyle="--", linewidth=0.5)

    fn = os.path.join(out_dir, "prior_injury_cluster_totals_1y.png")
    plt.tight_layout()
    plt.savefig(fn, dpi=150)
    plt.close()
    print(f"[viz] saved {fn}")


# ---------------------------------------------------------------------
# 3. Injury-events-level plots (clusters)
# ---------------------------------------------------------------------

def load_injuries_with_clusters() -> pd.DataFrame:
    fp = path(PROCESSED, "injuries_with_type_clusters.parquet")
    print(f"[load] injuries_with_type_clusters: {fp}")
    df = pd.read_parquet(fp)
    return df


def plot_injury_events_by_cluster(df: pd.DataFrame, out_dir: str) -> None:
    """Count events by injury_type_cluster."""

    if "injury_type_cluster" not in df.columns:
        return

    counts = (
        df["injury_type_cluster"]
        .fillna("None")
        .value_counts()
        .sort_values(ascending=False)
    )

    plt.figure(figsize=(8, 4))
    plt.bar(counts.index, counts.values)
    plt.ylabel("Number of injury events")
    plt.title("Injury events by cluster")
    plt.xticks(rotation=30, ha="right")
    plt.grid(True, axis="y", linestyle="--", linewidth=0.5)

    fn = os.path.join(out_dir, "injury_events_by_cluster.png")
    plt.tight_layout()
    plt.savefig(fn, dpi=150)
    plt.close()
    print(f"[viz] saved {fn}")


# ---------------------------------------------------------------------
# 4. Season-level model diagnostics
# ---------------------------------------------------------------------

def get_X_y_from_bundle_and_df(bundle, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    feature_cols = bundle["feature_cols"]
    print("Feature columns used:", feature_cols)
    print("rows:", len(df))
    print("positive labels:", df["y_injured_any"].sum())

    X = df[feature_cols].fillna(0.0).values
    y = df["y_injured_any"].values
    return X, y, feature_cols


def plot_feature_importances(bundle, feature_cols: List[str], out_dir: str) -> None:
    model = bundle["model"]
    importances = model.feature_importances_
    ser = pd.Series(importances, index=feature_cols).sort_values(ascending=False)

    top_k = min(20, len(ser))
    top = ser.head(top_k)

    plt.figure(figsize=(8, 6))
    plt.barh(top.index[::-1], top.values[::-1])
    plt.xlabel("Importance")
    plt.title("Season-level XGBoost feature importances (top 20)")
    plt.grid(True, axis="x", linestyle="--", linewidth=0.5)

    fn = os.path.join(out_dir, "season_model_feature_importances_top20.png")
    plt.tight_layout()
    plt.savefig(fn, dpi=150)
    plt.close()
    print(f"[viz] saved {fn}")


def plot_roc_and_calibration(bundle, df: pd.DataFrame, out_dir: str) -> None:
    X, y, feature_cols = get_X_y_from_bundle_and_df(bundle, df)
    model = bundle["model"]

    # simple train/test split for out-of-sample ROC + calibration
    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]

    # ROC
    auc = roc_auc_score(y_te, proba)
    fpr, tpr, _ = roc_curve(y_te, proba)

    plt.figure(figsize=(6, 6))
    RocCurveDisplay(fpr=fpr, tpr=tpr, roc_auc=auc, estimator_name="XGBoost").plot()
    plt.title(f"Season-level ROC (AUC={auc:.3f})")

    fn_roc = os.path.join(out_dir, "season_model_roc_curve.png")
    plt.tight_layout()
    plt.savefig(fn_roc, dpi=150)
    plt.close()
    print(f"[viz] saved {fn_roc}")

    # Calibration
    brier = brier_score_loss(y_te, proba)
    frac_pos, mean_pred = calibration_curve(y_te, proba, n_bins=10, strategy="quantile")

    plt.figure(figsize=(6, 6))
    plt.plot(mean_pred, frac_pos, marker="o", label="Empirical")
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability")
    plt.ylabel("Fraction of positives")
    plt.title(f"Season-level calibration (Brier={brier:.3f})")
    plt.legend()

    fn_cal = os.path.join(out_dir, "season_model_calibration_curve.png")
    plt.tight_layout()
    plt.savefig(fn_cal, dpi=150)
    plt.close()
    print(f"[viz] saved {fn_cal}")


def plot_season_roc_and_calibration(bundle, df: pd.DataFrame) -> None:
    out_dir = get_output_dir()
    plot_feature_importances(bundle, bundle["feature_cols"], out_dir)
    plot_roc_and_calibration(bundle, df, out_dir)


# ---------------------------------------------------------------------
# 5. Per-game next7 plots
# ---------------------------------------------------------------------

def load_per_game_next7() -> pd.DataFrame:
    fp = path(PROCESSED, "per_game_next7.parquet")
    print(f"[load] per_game_next7: {fp}")
    df = pd.read_parquet(fp)
    return df


def plot_per_game_injury_rate_by_position(df: pd.DataFrame, out_dir: str) -> None:
    """
    Per-game injury incidence (next7 label) by position bucket.
    Uses `pos_bucket` if present, else `position_main`.
    """

    if "y_injured_next7" not in df.columns:
        return

    pos_col = "pos_bucket" if "pos_bucket" in df.columns else "position_main"
    if pos_col not in df.columns:
        return

    tmp = (
        df.groupby(pos_col)["y_injured_next7"]
        .agg(["mean", "count"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )

    plt.figure(figsize=(6, 4))
    plt.bar(tmp[pos_col], tmp["mean"])
    plt.ylabel("P(injured in next 7 days)")
    plt.xlabel("Position cluster")
    plt.title("Per-game 7-day injury risk by position")
    plt.grid(True, axis="y", linestyle="--", linewidth=0.5)

    fn = os.path.join(out_dir, "pergame_next7_injury_rate_by_position.png")
    plt.tight_layout()
    plt.savefig(fn, dpi=150)
    plt.close()
    print(f"[viz] saved {fn}")


def plot_per_game_descriptives() -> None:
    """
    Simple descriptive histograms / distributions for per-game workload features.
    This version avoids deep-copying datetime columns to prevent ArrayMemoryError.
    """

    out_dir = get_output_dir()
    df = load_per_game_next7()

    # Drop non-numeric / heavy columns we don't need for histograms
    drop_cols = [
        "date",
        "team",
        "opp",
        "home_away",
        "position_main",
        "pos_bucket",
        "Acquired",
        "Relinquished",
    ]
    drop_cols = [c for c in drop_cols if c in df.columns]
    df2 = df.drop(columns=drop_cols).copy()

    # Columns we particularly care about if they exist
    candidate_cols = [
        "games_last_4d",
        "games_last_7d",
        "travel_miles",
        "avg_leg_miles",
    ]
    cols_to_plot = [c for c in candidate_cols if c in df2.columns]
    if not cols_to_plot:
        # fall back to all numeric columns (excluding label)
        numeric = df2.select_dtypes(include=[np.number])
        cols_to_plot = [c for c in numeric.columns if c != "y_injured_next7"]

    # One big grid of histograms
    n = len(cols_to_plot)
    ncols = 2
    nrows = int(np.ceil(n / ncols))

    plt.figure(figsize=(6 * ncols, 3 * nrows))
    for i, col in enumerate(cols_to_plot, start=1):
        plt.subplot(nrows, ncols, i)
        vals = df2[col].dropna()
        plt.hist(vals, bins=30)
        plt.title(col)
        plt.grid(True, linestyle="--", linewidth=0.5)

    plt.suptitle("Per-game workload descriptives", y=1.02)
    plt.tight_layout()

    fn = os.path.join(out_dir, "pergame_next7_workload_histograms.png")
    plt.savefig(fn, dpi=150)
    plt.close()
    print(f"[viz] saved {fn}")


# ---------------------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------------------

def main() -> None:
    out_dir = get_output_dir()

    # ---- Season-level features and model ----
    df_full = load_full_features()
    bundle = load_season_model_bundle()

    # high-level season descriptors
    plot_season_injury_rate(df_full, out_dir)
    plot_prior_injury_cluster_totals_1y(df_full, out_dir)

    # event-level descriptors
    injuries_df = load_injuries_with_clusters()
    plot_injury_events_by_cluster(injuries_df, out_dir)

    # model diagnostics
    plot_season_roc_and_calibration(bundle, df_full)

    # ---- Per-game next7 plots ----
    df_pg = load_per_game_next7()
    plot_per_game_injury_rate_by_position(df_pg, out_dir)
    plot_per_game_descriptives()

    print("\n[viz] All requested plots generated.")


if __name__ == "__main__":
    main()