import os
import re
import pandas as pd
from injury_risk.utils import path, INTERIM, PROCESSED

def first_col(df, *cands):
    for c in cands:
        if c in df.columns:
            return c
    return None

def parse_season_from_date(s):
    d = pd.to_datetime(s, errors="coerce")
    # NBA label year: Jan–Jun -> same year, Jul–Dec -> year+1
    return (d.dt.year + (d.dt.month >= 7).astype("Int64")).astype("Int64")

def split_names(s):
    if pd.isna(s): 
        return []
    txt = str(s)
    # remove notes like (10-day) / (G League) / injury tags inside parentheses
    txt = re.sub(r"\([^)]*\)", "", txt)
    # normalize separators
    txt = re.sub(r"\s+and\s+|/|&", ",", txt, flags=re.I)
    parts = [p.strip() for p in re.split(r"[;,]", txt) if p.strip()]
    return parts

def run():
    inj_fp = path(INTERIM, "injuries.parquet")
    if not os.path.exists(inj_fp):
        from injury_risk.ingest.kaggle_injuries import run as build_inj
        build_inj()
    inj0 = pd.read_parquet(inj_fp)

    psi = pd.read_parquet(path(PROCESSED, "player_season_index.parquet")).copy()

    # --- detect player-like column from your schema ---
    # prefer Relinquished (injured/held out), fall back to Acquired if needed
    player_col = first_col(inj0, "Relinquished", "Acquired", "player", "Player")
    date_col   = first_col(inj0, "date", "Date")
    if player_col is None or date_col is None:
        raise SystemExit(f"[labels] Expected columns not found. Have: {list(inj0.columns)}")

    # Build per-player rows: split multi-name entries and explode
    inj = inj0[[date_col, player_col]].rename(columns={date_col:"date", player_col:"player_blob"}).copy()
    inj["season"] = parse_season_from_date(inj["date"])
    inj = inj.dropna(subset=["season"])

    inj["players_list"] = inj["player_blob"].apply(split_names)
    inj = inj.explode("players_list").rename(columns={"players_list":"player"}).dropna(subset=["player"])

    # Clean obvious non-player strings
    bad_tokens = {"two-way", "g league", "10-day", "team", "coach", "staff"}
    inj = inj[~inj["player"].str.lower().isin(bad_tokens)]

    # Fuzzy person id
    inj["person_id_fuzzy"] = (
        inj["player"].astype(str).str.lower().str.replace(r"[^a-z0-9]+","_", regex=True)
    )

    # Fuzzy for psi (prefer full_name if present)
    if "full_name" in psi.columns:
        psi["person_id_fuzzy"] = (
            psi["full_name"].astype(str).str.lower().str.replace(r"[^a-z0-9]+","_", regex=True)
        )
    else:
        psi["person_id_fuzzy"] = psi["person_id"].astype(str)

    # Label: any injury-transaction recorded that season -> 1
    lab = (
        inj.dropna(subset=["person_id_fuzzy","season"])
           .groupby(["person_id_fuzzy","season"], as_index=False)
           .size()
           .rename(columns={"size":"injury_events"})
    )
    lab["y_injured_any"] = (lab["injury_events"] > 0).astype(int)

    X = (
        psi.merge(lab[["person_id_fuzzy","season","y_injured_any"]],
                  on=["person_id_fuzzy","season"], how="left")
          .drop(columns=["person_id_fuzzy"])
          .copy()
    )
    X["y_injured_any"] = X["y_injured_any"].fillna(0).astype(int)

    os.makedirs(PROCESSED, exist_ok=True)
    out_fp = path(PROCESSED, "labels_player_season.parquet")
    try:
        X.to_parquet(out_fp, index=False)
    except Exception:
        out_fp = path(PROCESSED, "labels_player_season.csv")
        X.to_csv(out_fp, index=False)

    print(f"[labels] wrote {out_fp} rows={len(X):,}")
    print(X.head(10).to_string(index=False))

if __name__ == "__main__":
    run()