import pandas as pd

from injury_risk.utils import INTERIM, PROCESSED, path, ensure_dirs


def run() -> str:
    """
    Build team-schedule features at the *player-season* level.

    Inputs:
      - 1_datasets/processed/player_season_index.parquet
          columns like: person_id, season, team_id, team_abbreviation, position, number
      - 1_datasets/interim/schedules_enriched.parquet
          columns should include at least:
            - team   (team abbreviation)
            - season (label year, e.g. 2016..2025)
            - is_b2b, is_3in4, is_5in7, travel_miles
            - optionally game_id

    Output:
      - 1_datasets/processed/features_schedule_team_level.parquet
          columns:
            person_id, season, games, b2b, three_in_four,
            five_in_seven, travel_miles, avg_leg_miles
    """
    ensure_dirs()

    # --- load player-season index ---
    psi_fp = path(PROCESSED, "player_season_index.parquet")
    psi = pd.read_parquet(psi_fp)
    if psi.empty:
        raise SystemExit(f"[season_features] player_season_index is empty: {psi_fp}")

    # make sure season is numeric
    if "season" in psi.columns:
        psi["season"] = pd.to_numeric(psi["season"], errors="coerce").astype("Int64")

    # choose team column from psi
    team_col_psi = "team_abbreviation" if "team_abbreviation" in psi.columns else None
    if team_col_psi is None:
        # fallback – you can adjust this if needed
        raise SystemExit(
            "[season_features] No 'team_abbreviation' column in player_season_index; "
            "cannot merge schedule features."
        )

    # --- load enriched schedules ---
    sch_fp = path(INTERIM, "schedules_enriched.parquet")
    sch = pd.read_parquet(sch_fp)

    # normalize column names
    # we expect a team column called 'team'
    if "team" not in sch.columns:
        # try a few common alternatives
        for alt in ["team_abbreviation", "TEAM", "team_id"]:
            if alt in sch.columns:
                sch = sch.rename(columns={alt: "team"})
                break

    if "team" not in sch.columns:
        raise SystemExit(
            f"[season_features] schedules_enriched has no team column. Columns: {list(sch.columns)}"
        )

    # ensure season numeric & aligns with label years (2016–2025)
    if "season" in sch.columns:
        sch["season"] = pd.to_numeric(sch["season"], errors="coerce").astype("Int64")
    else:
        raise SystemExit(
            f"[season_features] schedules_enriched has no 'season' column. Columns: {list(sch.columns)}"
        )

    # sanity: keep only seasons that appear in psi
    valid_seasons = psi["season"].dropna().unique()
    sch = sch[sch["season"].isin(valid_seasons)].copy()

    # --- aggregate schedule to team-season level ---
    agg_kwargs = {}

    # games: if we have game_id, count unique, else just number of rows
    if "game_id" in sch.columns:
        agg_kwargs["games"] = ("game_id", "nunique")
    else:
        agg_kwargs["games"] = ("team", "size")

    for col, out_name in [
        ("is_b2b", "b2b"),
        ("is_3in4", "three_in_four"),
        ("is_5in7", "five_in_seven"),
        ("travel_miles", "travel_miles"),
    ]:
        if col in sch.columns:
            agg_kwargs[out_name] = (col, "sum")

    sched_team = (
        sch.groupby(["team", "season"], as_index=False)
           .agg(**agg_kwargs)
    )

    # if travel_miles exists, compute average leg miles per game
    if "travel_miles" in sched_team.columns:
        sched_team["avg_leg_miles"] = (
            sched_team["travel_miles"] /
            sched_team["games"].clip(lower=1)
        )
    else:
        sched_team["travel_miles"] = 0.0
        sched_team["avg_leg_miles"] = 0.0

    # --- merge team-season features onto player-season index ---
    psi_for_merge = psi.rename(columns={team_col_psi: "team"}).copy()

    feats = psi_for_merge.merge(
        sched_team[["team", "season", "games", "b2b",
                    "three_in_four", "five_in_seven",
                    "travel_miles", "avg_leg_miles"]],
        on=["team", "season"],
        how="left",
    )

    # keep only what the baseline needs
    feature_cols = ["games", "b2b", "three_in_four",
                    "five_in_seven", "travel_miles", "avg_leg_miles"]

    # fill missing numeric values with 0
    for c in feature_cols:
        if c not in feats.columns:
            feats[c] = 0.0
        feats[c] = feats[c].fillna(0.0)

    out = path(PROCESSED, "features_schedule_team_level.parquet")
    feats_out = feats[["person_id", "season"] + feature_cols].copy()
    feats_out.to_parquet(out, index=False)

    print(f"[season_features] wrote {out} rows={len(feats_out):,}")
    print(feats_out.head(10).to_string(index=False))

    return out


if __name__ == "__main__":
    run()