"""
per_game_dataset.py

Build a per-game, per-player dataset by combining:
- schedules_enriched (team-game level)
- player_season_index (rosters)
- labels_player_season (season-level injury labels)

Each row = one player x one game.

Output:
    1_datasets/processed/per_game_dataset.parquet
"""

import os
import pandas as pd

from injury_risk.utils import path, INTERIM, PROCESSED, ensure_dirs


def load_parquet_or_csv(fp_parquet: str) -> pd.DataFrame:
    """
    Try to load a parquet file; if missing, try the same path with .csv.
    """
    if os.path.exists(fp_parquet):
        return pd.read_parquet(fp_parquet)

    base, _ = os.path.splitext(fp_parquet)
    csv_path = base + ".csv"
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    raise FileNotFoundError(f"Neither {fp_parquet} nor {csv_path} exists")


def build_per_game_dataset() -> str:
    ensure_dirs()

    # ---------------------------
    # 1. Load schedules_enriched
    # ---------------------------
    sch_fp = path(INTERIM, "schedules_enriched.parquet")
    print(f"[per_game] loading schedules from {sch_fp} ...")
    sch = load_parquet_or_csv(sch_fp)

    # Normalize / enforce expected columns
    # We expect: date, season, team, opp, home_away, is_b2b, is_3in4, is_5in7,
    #            games_last_4d, games_last_7d, travel_miles, avg_leg_miles (if present)
    # If some are missing, create them with safe defaults.

    # date
    if "date" not in sch.columns:
        raise RuntimeError("[per_game] schedules_enriched is missing 'date' column")
    sch["date"] = pd.to_datetime(sch["date"], errors="coerce")

    # season
    if "season" not in sch.columns:
        raise RuntimeError("[per_game] schedules_enriched is missing 'season' column")
    sch["season"] = pd.to_numeric(sch["season"], errors="coerce").astype("Int64")

    # team identifier – we’ll use column 'team' to match player_season_index.team_abbreviation
    if "team" not in sch.columns:
        raise RuntimeError("[per_game] schedules_enriched is missing 'team' column (abbr)")

    # optional features with defaults
    for col, default_val in [
        ("is_b2b", 0),
        ("is_3in4", 0),
        ("is_5in7", 0),
        ("games_last_4d", 0),
        ("games_last_7d", 0),
        ("travel_miles", 0.0),
        ("avg_leg_miles", 0.0),
    ]:
        if col not in sch.columns:
            print(f"[per_game] WARNING: schedules missing '{col}', filling with {default_val}")
            sch[col] = default_val

    # ---------------------------
    # 2. Load player_season_index
    # ---------------------------
    psi_fp = path(PROCESSED, "player_season_index.parquet")
    print(f"[per_game] loading player_season_index from {psi_fp} ...")
    psi = load_parquet_or_csv(psi_fp)

    # Expect person_id, season, team_abbreviation
    required_cols = ["person_id", "season", "team_abbreviation"]
    missing = [c for c in required_cols if c not in psi.columns]
    if missing:
        raise RuntimeError(f"[per_game] player_season_index missing columns: {missing}")

    # clean types
    psi["season"] = pd.to_numeric(psi["season"], errors="coerce").astype("Int64")
    psi["person_id"] = pd.to_numeric(psi["person_id"], errors="coerce").astype("Int64")
    psi["team_abbreviation"] = psi["team_abbreviation"].astype(str)

    # Deduplicate just in case
    psi = psi.drop_duplicates(subset=["person_id", "season", "team_abbreviation"])

    # ---------------------------
    # 3. Cross player-season with team games
    # ---------------------------
    # We join on (season, team_abbreviation) -> sch.team
    print("[per_game] merging schedules with rosters (one row per player-game)...")
    per_game = sch.merge(
        psi[["person_id", "season", "team_abbreviation"]],
        left_on=["season", "team"],
        right_on=["season", "team_abbreviation"],
        how="left",
        validate="m:m",  # team has many players; each player has many games
    )

    # Drop rows without a person_id (should be rare, e.g., schedule rows not matching rosters)
    before = len(per_game)
    per_game = per_game.dropna(subset=["person_id"]).copy()
    after = len(per_game)
    print(f"[per_game] player-game rows after dropping missing person_id: {after} (from {before})")

    per_game["person_id"] = per_game["person_id"].astype("Int64")

    # ---------------------------
    # 4. Attach season-level labels (y_injured_any)
    # ---------------------------
    labels_fp = path(PROCESSED, "labels_player_season.parquet")
    print(f"[per_game] loading labels from {labels_fp} ...")
    labels = load_parquet_or_csv(labels_fp)

    if "person_id" not in labels.columns or "season" not in labels.columns:
        raise RuntimeError("[per_game] labels_player_season missing 'person_id' or 'season'")

    # Ensure y_injured_any exists
    if "y_injured_any" not in labels.columns:
        raise RuntimeError("[per_game] labels_player_season missing 'y_injured_any'")

    labels["person_id"] = pd.to_numeric(labels["person_id"], errors="coerce").astype("Int64")
    labels["season"] = pd.to_numeric(labels["season"], errors="coerce").astype("Int64")

    labels_small = labels[["person_id", "season", "y_injured_any"]].drop_duplicates()

    # merge labels onto per_game
    per_game = per_game.merge(
        labels_small,
        on=["person_id", "season"],
        how="left",
        validate="m:1",  # many games per player-season, one label per player-season
    )

    # If any NaN remain, treat as 0 for now (no injury recorded)
    na_count = per_game["y_injured_any"].isna().sum()
    if na_count > 0:
        print(f"[per_game] WARNING: {na_count} rows with NaN y_injured_any; filling with 0")
    per_game["y_injured_any"] = per_game["y_injured_any"].fillna(0).astype(int)

    # ---------------------------
    # 5. Clean up and select columns
    # ---------------------------
    keep_cols = [
        # keys
        "person_id",
        "season",
        "date",
        "team",
        "opp",
        "home_away",
        # schedule load features
        "is_b2b",
        "is_3in4",
        "is_5in7",
        "games_last_4d",
        "games_last_7d",
        "travel_miles",
        "avg_leg_miles",
        # label
        "y_injured_any",
    ]
    # Only keep those that actually exist
    keep_cols = [c for c in keep_cols if c in per_game.columns]
    per_game = per_game[keep_cols].copy()

    per_game = per_game.sort_values(["person_id", "date"]).reset_index(drop=True)

    # ---------------------------
    # 6. Save
    # ---------------------------
    out_fp = path(PROCESSED, "per_game_dataset.parquet")
    os.makedirs(PROCESSED, exist_ok=True)
    per_game.to_parquet(out_fp, index=False)

    print(f"[per_game] wrote {out_fp} rows={len(per_game):,}")
    print("[per_game] label distribution (y_injured_any):")
    print(per_game["y_injured_any"].value_counts(dropna=False))

    return out_fp


if __name__ == "__main__":
    build_per_game_dataset()