# 2_data_preparation/src/injury_risk/features/prior_injuries.py

import os
import re
import pandas as pd

from injury_risk.utils import path, PROCESSED, INTERIM, ensure_dirs


# ---------------------------------------------------------------------------
# Original core logic (unchanged)
# ---------------------------------------------------------------------------

def _add_prior_features(g: pd.DataFrame, has_events: bool) -> pd.DataFrame:
    """
    g: rows for a single player_id/person_id, sorted by season.
    has_events: whether injury_events column exists.
    """
    g = g.sort_values("season").reset_index(drop=True)

    # 1-year lag: previous season injury yes/no
    g["prior_injured_any_1y"] = (
        g["y_injured_any"].shift(1).fillna(0).astype(int)
    )

    # 1-year lag: previous season event count (if available)
    if has_events:
        g["prior_injury_events_1y"] = (
            g["injury_events"].shift(1).fillna(0).astype(int)
        )
    else:
        g["prior_injury_events_1y"] = 0

    # Rolling 3-year window *before* current season
    # (use shift(1) so we exclude the current season)
    # For "any injury in last 3 years", we can base on y_injured_any
    roll_any_3y = (
        g["y_injured_any"]
        .rolling(window=3, min_periods=1)
        .max()
        .shift(1)
        .fillna(0)
        .astype(int)
    )
    g["prior_injured_any_3y"] = roll_any_3y

    if has_events:
        roll_events_3y = (
            g["injury_events"]
            .rolling(window=3, min_periods=1)
            .sum()
            .shift(1)
            .fillna(0)
            .astype(int)
        )
        g["prior_injury_events_3y"] = roll_events_3y
    else:
        g["prior_injury_events_3y"] = 0

    # Cumulative count of injured seasons *before* current season
    g["prior_injury_count_career"] = (
        g["y_injured_any"].cumsum().shift(1).fillna(0).astype(int)
    )

    return g


# ---------------------------------------------------------------------------
# NEW: helper functions for injury-type cluster priors
# ---------------------------------------------------------------------------

def _clean_name(s: str) -> str:
    """Normalize player names for matching."""
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"[^a-z\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _season_from_date(dt: pd.Timestamp) -> int:
    """
    Map an injury date to a season label.

    Simple convention:
      if month >= 7 -> season = year
      else          -> season = year - 1
    """
    if pd.isna(dt):
        return None
    y = dt.year
    m = dt.month
    return y if m >= 7 else (y - 1)


def _load_players_master_for_match() -> pd.DataFrame:
    """
    Load players_master and keep (person_id, full_name_clean) for name matching.

    We also enforce uniqueness on full_name_clean to allow a many-to-one merge:
    many injuries per (cleaned) name, but only one row per cleaned name in players.
    """
    pm_parquet = path(INTERIM, "players_master.parquet")
    pm_csv = path(INTERIM, "players_master.csv")

    if os.path.exists(pm_parquet):
        df = pd.read_parquet(pm_parquet)
    elif os.path.exists(pm_csv):
        df = pd.read_csv(pm_csv)
    else:
        raise FileNotFoundError(
            "[prior_injuries] players_master.(parquet|csv) not found in INTERIM"
        )

    if "person_id" not in df.columns or "full_name" not in df.columns:
        raise RuntimeError(
            "[prior_injuries] players_master must contain 'person_id' and 'full_name'"
        )

    df = df.copy()
    df["person_id"] = pd.to_numeric(df["person_id"], errors="coerce").astype("Int64")
    df["full_name_clean"] = df["full_name"].astype(str).map(_clean_name)

    # ⚠️ NEW: enforce one row per cleaned name to satisfy validate="m:1"
    df = (
        df
        .dropna(subset=["person_id", "full_name_clean"])
        .sort_values(["full_name_clean", "person_id"])
        .drop_duplicates(subset=["full_name_clean"], keep="first")
    )

    return df[["person_id", "full_name_clean"]]


def _load_injuries_with_clusters() -> pd.DataFrame:
    """
    Load injuries WITH type clusters if possible, else raise.
    """
    fp_clusters = path(PROCESSED, "injuries_with_type_clusters.parquet")
    if not os.path.exists(fp_clusters):
        raise FileNotFoundError(
            f"[prior_injuries] {fp_clusters} not found; injury-type priors skipped."
        )

    df = pd.read_parquet(fp_clusters)
    print(f"[prior_injuries] loaded injuries_with_type_clusters: {fp_clusters}")

    if "date" not in df.columns or "Relinquished" not in df.columns:
        raise RuntimeError(
            "[prior_injuries] injuries_with_type_clusters must have 'date' and 'Relinquished'. "
            f"Columns present: {list(df.columns)}"
        )

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    return df


def _build_cluster_prior_features(base: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-cluster prior counts for (person_id, season), using
    injuries_with_type_clusters + players_master for mapping.

    base: DataFrame with at least (person_id, season) rows to align with.
    Returns:
        DataFrame with same (person_id, season) plus new columns:
            prior_<CLUSTER>_events_1y
            prior_<CLUSTER>_events_3y
            prior_<CLUSTER>_events_career
        for each cluster present (e.g. LE_ST, LE_JB, UB, CB, CI).
    """
    injuries = _load_injuries_with_clusters()
    players = _load_players_master_for_match()

    # 1) match injuries -> person_id via cleaned names
    injuries = injuries.copy()
    injuries["rel_clean"] = injuries["Relinquished"].astype(str).map(_clean_name)
    injuries = injuries[injuries["rel_clean"] != ""].copy()

    merged = injuries.merge(
        players,
        left_on="rel_clean",
        right_on="full_name_clean",
        how="left",
        validate="m:1",
    )
    n_total = len(merged)
    n_matched = merged["person_id"].notna().sum()
    print(
        f"[prior_injuries] matched injuries to players (for clusters): "
        f"{n_matched} / {n_total} ({n_matched / max(n_total, 1):.1%})"
    )

    merged = merged.dropna(subset=["person_id"]).copy()
    merged["person_id"] = merged["person_id"].astype("Int64")

    # 2) season of injury
    merged["season"] = merged["date"].map(_season_from_date)
    merged["season"] = pd.to_numeric(merged["season"], errors="coerce").astype("Int64")
    merged = merged.dropna(subset=["season"]).copy()

    # 3) identify cluster one-hot columns: is_cluster_*
    cluster_cols = [c for c in merged.columns if c.startswith("is_cluster_")]
    if not cluster_cols:
        print(
            "[prior_injuries] no is_cluster_* columns found in injuries_with_type_clusters; "
            "skipping cluster priors."
        )
        return pd.DataFrame(columns=["person_id", "season"])

    # 4) aggregate cluster event counts per (person_id, season)
    agg_dict = {}
    for col in cluster_cols:
        suffix = col.replace("is_cluster_", "")   # e.g. LE_ST
        agg_dict[f"events_{suffix}"] = (col, "sum")

    per_season = (
        merged.groupby(["person_id", "season"])
        .agg(**agg_dict)
        .reset_index()
    )

    print("[prior_injuries] aggregated cluster events per (person_id, season):")
    print(per_season.head())

    # 5) align with base (fill missing seasons with 0 events)
    df = base[["person_id", "season"]].drop_duplicates().copy()
    df = df.merge(per_season, on=["person_id", "season"], how="left")
    cluster_event_cols = [c for c in df.columns if c.startswith("events_")]
    df[cluster_event_cols] = df[cluster_event_cols].fillna(0).astype(int)

    # 6) group by person and compute prior 1y / 3y / career using season ordering
    def _add_cluster_lags(g: pd.DataFrame) -> pd.DataFrame:
        g = g.sort_values("season").reset_index(drop=True)
        for col in cluster_event_cols:
            base_name = col.replace("events_", "")  # e.g. LE_ST

            # 1-year lag
            g[f"prior_{base_name}_events_1y"] = (
                g[col].shift(1).fillna(0).astype(int)
            )

            # 3-year rolling sum before current season
            g[f"prior_{base_name}_events_3y"] = (
                g[col]
                .rolling(window=3, min_periods=1)
                .sum()
                .shift(1)
                .fillna(0)
                .astype(int)
            )

            # Career cumulative before current season
            g[f"prior_{base_name}_events_career"] = (
                g[col].cumsum().shift(1).fillna(0).astype(int)
            )

        return g

    df = (
        df.groupby("person_id", group_keys=False)
          .apply(_add_cluster_lags)
    )

    # Keep only keys + the new prior_* columns
    keep_cols = ["person_id", "season"] + [
        c for c in df.columns
        if c.startswith("prior_") and c.endswith(("_1y", "_3y", "_career"))
    ]
    df = df[keep_cols].copy()

    print("[prior_injuries] built cluster prior features with columns:")
    print([c for c in df.columns if c not in ("person_id", "season")])

    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run() -> str:
    ensure_dirs()

    labels_fp = path(PROCESSED, "labels_player_season.parquet")
    if not os.path.exists(labels_fp):
        raise SystemExit(f"[prior_injuries] missing labels file: {labels_fp}")

    labels = pd.read_parquet(labels_fp)
    if "person_id" not in labels.columns or "season" not in labels.columns:
        raise SystemExit(
            f"[prior_injuries] labels_player_season must have person_id and season. "
            f"Columns present: {list(labels.columns)}"
        )

    if "y_injured_any" not in labels.columns:
        raise SystemExit(
            "[prior_injuries] labels_player_season must contain 'y_injured_any'."
        )

    # Some versions may also have injury_events; use it if available.
    has_events = "injury_events" in labels.columns

    # Basic cleanliness
    df = labels.copy()
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["season", "person_id"]).copy()

    # Group by person_id and add lag/rolling features (original behavior)
    df = (
        df.groupby("person_id", group_keys=False)
          .apply(lambda g: _add_prior_features(g, has_events))
    )

    # Keep only the original feature columns
    feature_cols = [
        "person_id",
        "season",
        "prior_injured_any_1y",
        "prior_injury_events_1y",
        "prior_injured_any_3y",
        "prior_injury_events_3y",
        "prior_injury_count_career",
    ]
    feats = df[feature_cols].copy()

    # ------------------------------------------------------------------
    # NEW: add injury-type cluster priors (if files exist)
    # ------------------------------------------------------------------
    try:
        cluster_feats = _build_cluster_prior_features(feats[["person_id", "season"]])
        if not cluster_feats.empty:
            feats = feats.merge(
                cluster_feats,
                on=["person_id", "season"],
                how="left",
            )
            # fill NaNs from cluster features (if any) with 0
            new_cols = [
                c for c in feats.columns
                if c not in feature_cols + ["person_id", "season"]
            ]
            if new_cols:
                feats[new_cols] = feats[new_cols].fillna(0).astype(int)
                print(
                    "[prior_injuries] added cluster prior features: "
                    f"{new_cols}"
                )
        else:
            print(
                "[prior_injuries] no cluster prior features created "
                "(empty cluster_feats)."
            )
    except FileNotFoundError as e:
        print(f"[prior_injuries] cluster priors skipped (file missing): {e}")
    except Exception as e:
        print(f"[prior_injuries] WARNING: failed to build cluster priors: {e}")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    out_fp = path(PROCESSED, "features_prior_injuries.parquet")
    feats.to_parquet(out_fp, index=False)

    # Simple diagnostics
    print(f"[prior_injuries] wrote {out_fp} rows={len(feats):,}")
    print(
        "[prior_injuries] positive rate (prior_injured_any_1y): "
        f"{feats['prior_injured_any_1y'].mean():.3f}"
    )
    print(
        "[prior_injuries] positive rate (prior_injured_any_3y): "
        f"{feats['prior_injured_any_3y'].mean():.3f}"
    )

    return out_fp


if __name__ == "__main__":
    run()
