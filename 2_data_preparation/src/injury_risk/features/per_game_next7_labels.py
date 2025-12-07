# 2_data_preparation/src/injury_risk/features/per_game_next7_labels.py
#
# Build per-game labels: "injury in next 7 days?"
# - uses transaction-style injuries feed (injuries.parquet)
# - reuses existing name_map.parquet + ALIASES
# - maps candidate names -> players_master (person_id, full_name)
# - outputs: per_game_next7.parquet with y_injured_next7

import os
import re
from typing import List

import numpy as np
import pandas as pd

from injury_risk.utils import path, INTERIM, PROCESSED, ensure_dirs


# -------------------- CONFIG / CONSTANTS --------------------

ALIASES = {
    "Jimmy Butler": "Jimmy Butler",
    "Luka Doncic": "Luka Dončić",
    "Marcus Morris": "Marcus Morris Sr.",
    "Maximilian Kleber": "Maxi Kleber",
    "Reggie Bullock": "Reggie Bullock",
    "Ogugua Anunoby": "OG Anunoby",
    "Raulzinho Neto": "Raul Neto",
    "James McAdoo": "James Michael McAdoo",
    "Nicolas Claxton": "Nic Claxton",
    "Mohamed Bamba": "Mo Bamba",
}

JUNK_LOWER = {"two-way", "g league", "10-day", "team", "coach", "staff"}

NAME_RX = re.compile(
    r"\b([A-Z][a-z]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-z]+){1,2})\b"
)


# -------------------- Helpers --------------------

def season_from_date(s: pd.Series) -> pd.Series:
    """Calendar date -> NBA season label year (Jan–Jun => same year; Jul–Dec => year+1)."""
    d = pd.to_datetime(s, errors="coerce")
    return (d.dt.year + (d.dt.month >= 7).astype("Int64")).astype("Int64")


def split_names(s) -> List[str]:
    if pd.isna(s):
        return []
    t = str(s)
    t = re.sub(r"\([^)]*\)", "", t)  # remove (...) notes
    t = re.sub(r"\s+and\s+|/|&", ",", t, flags=re.I)  # unify separators
    parts = [p.strip(" .") for p in re.split(r"[;,]", t) if p.strip()]
    return parts


def names_from_notes(notes: str) -> List[str]:
    if not isinstance(notes, str) or not notes:
        return []
    return [m.group(1) for m in NAME_RX.finditer(notes)]


def normalize_name_key(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )


def load_players_master() -> pd.DataFrame:
    """Load players_master (CSV or Parquet) and ensure person_id + full_name exist."""
    pm_parq = path(INTERIM, "players_master.parquet")
    pm_csv = path(INTERIM, "players_master.csv")

    if os.path.exists(pm_parq):
        print(f"[per_game_next7] loading players_master from {pm_parq} ...")
        pm = pd.read_parquet(pm_parq)
    elif os.path.exists(pm_csv):
        print(f"[per_game_next7] loading players_master from {pm_csv} ...")
        pm = pd.read_csv(pm_csv)
    else:
        raise SystemExit(
            "[per_game_next7] players_master not found in INTERIM; "
            "run nba_players.py first."
        )

    required = {"person_id", "full_name"}
    missing = required - set(pm.columns)
    if missing:
        raise SystemExit(
            f"[per_game_next7] players_master missing columns: {missing}"
        )

    pm = pm.copy()
    pm["name_key"] = normalize_name_key(pm["full_name"])
    pm["person_id"] = pd.to_numeric(pm["person_id"], errors="coerce").astype("Int64")

    print(
        f"[per_game_next7] players_master shape={pm.shape}, "
        f"unique name_key={pm['name_key'].nunique()}"
    )
    return pm[["person_id", "full_name", "name_key"]]


def load_injuries_with_names() -> pd.DataFrame:
    """
    Load transaction-style injuries and extract candidate player names
    from Relinquished / Acquired / Notes, along with date + season.
    Returns columns: season, date, candidate, source_col
    """
    inj_fp = path(INTERIM, "injuries.parquet")
    if not os.path.exists(inj_fp):
        raise SystemExit(f"[per_game_next7] injuries.parquet not found at {inj_fp}")

    inj0 = pd.read_parquet(inj_fp)

    # tolerate casing
    cols = {c.lower(): c for c in inj0.columns}
    date_col = cols.get("date")
    rel_col = cols.get("relinquished")
    acq_col = cols.get("acquired")
    notes_col = cols.get("notes")

    if not date_col:
        raise SystemExit(f"[per_game_next7] injuries needs a 'date' column. Have: {list(inj0.columns)}")

    inj = inj0[[date_col] + [c for c in [rel_col, acq_col, notes_col] if c]].copy()
    inj.rename(columns={date_col: "date"}, inplace=True)
    inj["season"] = season_from_date(inj["date"])
    inj = inj.dropna(subset=["season"])

    parts = []

    if rel_col:
        tmp = inj[["season", "date", rel_col]].rename(columns={rel_col: "blob"})
        tmp["source_col"] = "Relinquished"
        parts.append(tmp)

    if acq_col:
        tmp = inj[["season", "date", acq_col]].rename(columns={acq_col: "blob"})
        tmp["source_col"] = "Acquired"
        parts.append(tmp)

    names_df = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=["season", "date", "blob", "source_col"])
    )

    names_df["candidate"] = names_df["blob"].apply(split_names)
    names_df = names_df.explode("candidate").dropna(subset=["candidate"])

    # from Notes as well
    if notes_col:
        nd = inj[["season", "date", notes_col]].rename(columns={notes_col: "notes"})
        nd["candidate"] = nd["notes"].apply(names_from_notes)
        nd = nd.explode("candidate").dropna(subset=["candidate"])
        nd["source_col"] = "Notes"
        names_df = pd.concat(
            [names_df[["season", "date", "candidate", "source_col"]], nd],
            ignore_index=True,
        )

    # clean + remove junk
    names_df["candidate"] = (
        names_df["candidate"]
        .astype(str)
        .str.replace(r"[^A-Za-z0-9' .-]", "", regex=True)
        .str.strip()
    )
    names_df = names_df[names_df["candidate"].str.len() >= 3]
    names_df = names_df[
        ~names_df["candidate"].str.lower().isin(JUNK_LOWER)
    ].copy()

    return names_df


def map_candidates_to_players(names_df: pd.DataFrame, pm: pd.DataFrame) -> pd.DataFrame:
    """
    Use existing name_map.parquet + manual ALIASES + players_master
    to map candidate strings -> mapped_name -> name_key -> person_id.
    Returns an events DataFrame with: person_id, season, date
    """
    # 1) existing fuzzy map cache
    cache_fp = path(PROCESSED, "name_map.parquet")
    if not os.path.exists(cache_fp):
        raise SystemExit(
            f"[per_game_next7] name_map.parquet not found at {cache_fp}; "
            "run labels_from_transactions.py first."
        )

    nm = pd.read_parquet(cache_fp)
    # Some versions may use "mapped" or "mapped_name"
    mapped_col = "mapped"
    if "mapped_name" in nm.columns and "mapped" not in nm.columns:
        mapped_col = "mapped_name"

    cache = dict(zip(nm["candidate"], nm[mapped_col]))

    # 2) apply mapping: aliases first, then cache
    mapped = names_df["candidate"].map(ALIASES)
    mapped = mapped.fillna(names_df["candidate"].map(cache))
    names_df = names_df.assign(mapped_name=mapped)

    hit = names_df.dropna(subset=["mapped_name"]).copy()
    print(
        f"[per_game_next7] mapped name strings (via cache/ALIASES): "
        f"{hit['candidate'].nunique()} / {names_df['candidate'].nunique()} unique"
    )

    if hit.empty:
        print("[per_game_next7] WARNING: no candidates mapped to any roster names.")
        return pd.DataFrame(columns=["person_id", "season", "date"])

    hit["name_key"] = normalize_name_key(hit["mapped_name"])

    # 3) join to players_master on normalized name
    events = (
        hit[["season", "date", "name_key"]]
        .merge(pm[["person_id", "name_key"]], on="name_key", how="left")
    )

    before = len(events)
    events = events.dropna(subset=["person_id"]).copy()
    events["person_id"] = events["person_id"].astype("Int64")
    events["date"] = pd.to_datetime(events["date"], errors="coerce").dt.normalize()
    events = events.dropna(subset=["date"])

    after = len(events)
    print(
        f"[per_game_next7] player-mapped events: {after:,} / {before:,} rows "
        f"({events['person_id'].nunique()} unique players)"
    )

    events = events[["person_id", "season", "date"]].drop_duplicates()
    return events


def build_next7_labels(events: pd.DataFrame) -> pd.DataFrame:
    """
    For each injury event (person_id, date_injury),
    mark previous 7 days as "at risk":
      game_date in [injury_date - 7, injury_date - 1] -> label 1

    Returns DataFrame: person_id, date, y_injured_next7
    """
    if events.empty:
        print("[per_game_next7] no events provided to build_next7_labels; returning empty labels.")
        return pd.DataFrame(columns=["person_id", "date", "y_injured_next7"])

    base = events[["person_id", "date"]].drop_duplicates()
    base = base.rename(columns={"date": "injury_date"})

    frames = []
    for k in range(1, 8):  # 1..7 days before
        tmp = base.copy()
        tmp["date"] = tmp["injury_date"] - pd.Timedelta(days=k)
        frames.append(tmp[["person_id", "date"]])

    label_dates = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates()
        .assign(y_injured_next7=1)
    )

    print(
        f"[per_game_next7] generated {len(label_dates):,} player-date label rows "
        f"(injury within next 7 days)."
    )

    return label_dates


def run():
    ensure_dirs()

    # 1) load per-game dataset
    pg_fp = path(PROCESSED, "per_game_dataset.parquet")
    if not os.path.exists(pg_fp):
        raise SystemExit(
            f"[per_game_next7] per_game_dataset.parquet not found at {pg_fp}; "
            "run per_game_dataset.py first."
        )

    pg = pd.read_parquet(pg_fp)
    print(f"[per_game_next7] loaded per_game_dataset: {pg_fp} shape={pg.shape}")

    if "person_id" not in pg.columns or "date" not in pg.columns:
        raise SystemExit(
            "[per_game_next7] per_game_dataset must have 'person_id' and 'date' columns."
        )

    pg["date"] = pd.to_datetime(pg["date"], errors="coerce").dt.normalize()
    pg = pg.dropna(subset=["date", "person_id"]).copy()
    pg["person_id"] = pg["person_id"].astype("Int64")

    # 2) load injuries and build candidate names
    print("[per_game_next7] extracting injury events from injuries.parquet...")
    names_df = load_injuries_with_names()
    print(
        f"[per_game_next7] extracted {len(names_df):,} candidate name mentions "
        f"({names_df['candidate'].nunique():,} unique)."
    )

    # 3) load players_master and map candidates -> person_id
    pm = load_players_master()
    events = map_candidates_to_players(names_df, pm)

    # limit to relevant date window
    if not events.empty:
        min_game_date = pg["date"].min()
        max_game_date = pg["date"].max()
        events = events[
            (events["date"] >= min_game_date - pd.Timedelta(days=7))
            & (events["date"] <= max_game_date + pd.Timedelta(days=1))
        ].copy()

    # 4) build next-7-day labels
    label_dates = build_next7_labels(events)

    # 5) merge labels into per-game dataset
    df = pg.merge(label_dates, on=["person_id", "date"], how="left")
    df["y_injured_next7"] = df["y_injured_next7"].fillna(0).astype(int)

    out_fp = path(PROCESSED, "per_game_next7.parquet")
    df.to_parquet(out_fp, index=False)
    print(
        f"[per_game_next7] wrote {out_fp} rows={len(df):,}, "
        f"positive labels={int(df['y_injured_next7'].sum()):,}"
    )
    print(
        df["y_injured_next7"].value_counts(normalize=True)
        .rename("fraction")
        .to_string()
    )


if __name__ == "__main__":
    run()