import numpy as np
import pandas as pd
from injury_risk.utils import path, PROCESSED, ensure_dirs


def load_parquet(name: str) -> pd.DataFrame:
    fp = path(PROCESSED, name)
    print(f"[load] {fp}")
    return pd.read_parquet(fp)


def coerce_keys(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if "person_id" not in df.columns or "season" not in df.columns:
        raise RuntimeError(f"[{name}] missing person_id or season columns")
    df = df.copy()
    df["person_id"] = pd.to_numeric(df["person_id"], errors="coerce").astype("Int64")
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")
    return df


def dedupe_by_key(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Ensure at most one row per (person_id, season)."""
    before = len(df)
    df = (
        df.sort_values(["person_id", "season"])
          .drop_duplicates(["person_id", "season"], keep="first")
          .reset_index(drop=True)
    )
    after = len(df)
    if after < before:
        print(f"[dedupe] {name}: {before} -> {after} rows after dropping duplicates")
    return df


def main():
    ensure_dirs()

    # ---- 1. LOAD LABELS ----
    try:
        labels = load_parquet("season_labels.parquet")
        print("[labels] using season_labels.parquet")
    except FileNotFoundError:
        print(
            "[labels] season_labels.parquet not found – "
            "falling back to labels_player_season.parquet"
        )
        labels = load_parquet("labels_player_season.parquet")
        needed = ["person_id", "season", "y_injured_any"]
        missing = [c for c in needed if c not in labels.columns]
        if missing:
            raise RuntimeError(
                f"labels_player_season.parquet is missing required columns: {missing}"
            )
        labels = labels[needed].copy()

    # ---- 2. LOAD FEATURE TABLES ----
    schedule = load_parquet("features_schedule_team_level.parquet")
    physical = load_parquet("features_player_physical.parquet")
    prior_inj = load_parquet("features_prior_injuries.parquet")

    # ---- 3. COERCE KEYS TO INT & DEDUPE ----
    labels = coerce_keys(labels, "labels")
    schedule = dedupe_by_key(coerce_keys(schedule, "schedule"), "schedule")
    physical = dedupe_by_key(coerce_keys(physical, "physical"), "physical")
    prior_inj = dedupe_by_key(coerce_keys(prior_inj, "prior_injuries"), "prior_injuries")

    # ---- 4. MERGE ALL FEATURES ON (person_id, season) ----
    df = labels.merge(
        schedule,
        on=["person_id", "season"],
        how="left",
    )
    df = df.merge(
        physical,
        on=["person_id", "season"],
        how="left",
    )
    df = df.merge(
        prior_inj,
        on=["person_id", "season"],
        how="left",
    )

    print("[merge] final shape:", df.shape)

    # ---- 5. CAST NUMERIC COLUMNS ----
    # Base numeric columns we know about
    base_numeric_cols = [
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

    # Dynamically include all prior/cluster event features, e.g.:
    # prior_LE_ST_events_1y, prior_LE_ST_events_3y, prior_CI_events_career, etc.
    cluster_like_cols = [
        c
        for c in df.columns
        if c.startswith("prior_") and ("events" in c or c.endswith("_career"))
    ]

    # Merge and de-duplicate while preserving order
    numeric_cols = []
    for c in base_numeric_cols + cluster_like_cols:
        if c not in numeric_cols:
            numeric_cols.append(c)

    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---- 6. FEATURE ENGINEERING (same as XGBoost scripts) ----
    if "height_in" in df.columns and "weight_lb" in df.columns:
        df["bmi_like"] = df["weight_lb"] / (df["height_in"] ** 2)
        df["height_x_weight"] = df["height_in"] * df["weight_lb"]
    else:
        df["bmi_like"] = np.nan
        df["height_x_weight"] = np.nan

    df["games_x_b2b"] = df.get("games", 0) * df.get("b2b", 0)
    df["games_x_three_in_four"] = df.get("games", 0) * df.get("three_in_four", 0)
    df["games_x_travel"] = df.get("games", 0) * df.get("travel_miles", 0)

    # avoid division-by-zero; if games is missing, default 1
    games_safe = df.get("games", pd.Series(1, index=df.index)).replace(0, 1)
    df["travel_per_game"] = df.get("travel_miles", 0) / games_safe

    df["prior1y_x_games"] = df.get("prior_injured_any_1y", 0) * df.get("games", 0)
    df["prior1y_x_travel"] = df.get("prior_injured_any_1y", 0) * df.get("travel_miles", 0)
    df["prior3y_x_games"] = df.get("prior_injured_any_3y", 0) * df.get("games", 0)

    df["age_sq"] = df.get("age", 0) ** 2
    df["experience_sq"] = df.get("experience", 0) ** 2

    df["log_travel_miles"] = np.log(df.get("travel_miles", 0) + 1.0)
    df["log_avg_leg_miles"] = np.log(df.get("avg_leg_miles", 0) + 1.0)

    # ---- 7. SAVE ----
    out_fp = path(PROCESSED, "full_features_for_model.parquet")
    df.to_parquet(out_fp, index=False)
    print(f"[save] wrote {out_fp} rows={len(df)}")
    if "y_injured_any" in df.columns:
        print("[labels] positive rate (y_injured_any):", df["y_injured_any"].mean())


if __name__ == "__main__":
    main()