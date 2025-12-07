import os
import numpy as np
import pandas as pd

from injury_risk.utils import path, INTERIM, PROCESSED

def run():
    # ---- load inputs ----
    sch_fp = path(INTERIM, "schedules_enriched.parquet")
    psi_fp = path(PROCESSED, "player_season_index.parquet")

    sch = pd.read_parquet(sch_fp)
    psi = pd.read_parquet(psi_fp)

    # ---- aggregate schedule per team-season ----
    # schedules_enriched.parquet is at game level with flags and travel distance
    agg = (
        sch.groupby(["team", "season"], as_index=False)
           .agg(
               games=("date", "count"),
               b2b=("is_b2b", "sum"),
               three_in_four=("is_3in4", "sum"),
               five_in_seven=("is_5in7", "sum"),
               travel_miles=("travel_miles", "sum"),
               avg_leg_miles=("travel_miles", "mean"),
           )
    )

    # ---- attach to player-season index ----
    # psi has one row per (person_id, season, team). Team column may be 'team_abbreviation'.
    if "team_abbreviation" in psi.columns:
        psi_team = psi.rename(columns={"team_abbreviation": "team"})
    else:
        psi_team = psi.copy()
        if "team" not in psi_team.columns:
            psi_team["team"] = np.nan

    X = (
        psi_team.merge(agg, on=["team", "season"], how="left")
                .sort_values(["person_id", "season"])
                .reset_index(drop=True)
    )

    # ---- write out ----
    os.makedirs(PROCESSED, exist_ok=True)
    out_fp = path(PROCESSED, "features_schedule_team_level.parquet")
    try:
        X.to_parquet(out_fp, index=False)
    except Exception:
        out_fp = path(PROCESSED, "features_schedule_team_level.csv")
        X.to_csv(out_fp, index=False)

    print(f"[features_schedule] wrote {out_fp} rows={len(X):,}")
    print(X.head(8).to_string(index=False))

if __name__ == "__main__":
    run()
