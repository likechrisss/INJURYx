# 2_data_preparation/src/injury_risk/features/player_physical.py

import os
import re
from typing import Optional

import pandas as pd

from injury_risk.utils import path, INTERIM, PROCESSED


# ---------- helpers to clean the weird Series-like strings ----------

def _first_value_str(raw: object) -> Optional[str]:
    """
    players_master.csv has things like:
      "0    6-8\\nName: HEIGHT, dtype: object"
    This pulls out the actual value ("6-8", "243", "1999-09-19T00:00:00", "Guard", etc.)
    """
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw)

    # take first non-empty line
    line = ""
    for ln in s.splitlines():
        if ln.strip():
            line = ln
            break
    if not line:
        return None

    # example line: "0    6-8" or "0    243"
    parts = line.strip().split()
    if len(parts) >= 2 and parts[0].isdigit():
        return parts[1]
    return parts[-1] if parts else None


def parse_height_inches(raw: object) -> Optional[float]:
    v = _first_value_str(raw)
    if not v:
        return None
    v = v.strip()

    # pattern like "6-8"
    m = re.match(r"^(\d+)\s*-\s*(\d+)$", v)
    if m:
        ft = int(m.group(1))
        inch = int(m.group(2))
        return float(ft * 12 + inch)

    # pattern like 6'8"
    m = re.match(r"^(\d+)'\s*(\d+)", v)
    if m:
        ft = int(m.group(1))
        inch = int(m.group(2))
        return float(ft * 12 + inch)

    # sometimes it's already a plain number
    try:
        return float(v)
    except ValueError:
        return None


def parse_weight_lb(raw: object) -> Optional[float]:
    v = _first_value_str(raw)
    if not v:
        return None
    v = v.strip()
    # strip trailing non-digits (units, commas, etc.)
    v = re.sub(r"[^\d.]+$", "", v)
    try:
        return float(v)
    except ValueError:
        return None


def parse_birth_year(raw: object) -> Optional[int]:
    v = _first_value_str(raw)
    if not v:
        return None
    dt = pd.to_datetime(v, errors="coerce")
    if pd.isna(dt):
        return None
    return int(dt.year)


# ---------- main run() ----------

def run() -> None:
    # 1) load players_master (from CSV, which contains the height/weight/birth data)
    pm_csv = path(INTERIM, "players_master.csv")
    pm_parq = path(INTERIM, "players_master.parquet")

    if os.path.exists(pm_csv):
        print(f"[player_physical] loading players_master from {pm_csv} ...")
        pm = pd.read_csv(pm_csv)
    elif os.path.exists(pm_parq):
        print(f"[player_physical] loading players_master from {pm_parq} ...")
        pm = pd.read_parquet(pm_parq)
    else:
        raise SystemExit(
            "[player_physical] ERROR: players_master.csv/parquet not found in interim."
        )

    print(f"[player_physical] players_master shape: {pm.shape}")
    print(f"[player_physical] players_master columns: {list(pm.columns)}")

    # ensure person_id is numeric
    if "person_id" not in pm.columns:
        raise SystemExit("[player_physical] ERROR: players_master missing 'person_id' column.")
    pm["person_id"] = pd.to_numeric(pm["person_id"], errors="coerce").astype("Int64")

    # 2) parse height, weight, birth_year from the weird raw columns
    # height
    if "height_raw" in pm.columns:
        print("[player_physical] INFO: parsing height from 'height_raw' ...")
        pm["height_in"] = pm["height_raw"].apply(parse_height_inches)
    elif "height" in pm.columns:
        print("[player_physical] INFO: parsing height from 'height' ...")
        pm["height_in"] = pm["height"].apply(parse_height_inches)
    else:
        print("[player_physical] WARNING: no height_raw/height column; height_in will be NaN")
        pm["height_in"] = pd.NA

    # weight
    if "weight_raw" in pm.columns:
        print("[player_physical] INFO: parsing weight from 'weight_raw' ...")
        pm["weight_lb"] = pm["weight_raw"].apply(parse_weight_lb)
    elif "weight" in pm.columns:
        print("[player_physical] INFO: parsing weight from 'weight' ...")
        pm["weight_lb"] = pm["weight"].apply(parse_weight_lb)
    else:
        print("[player_physical] WARNING: no weight_raw/weight column; weight_lb will be NaN")
        pm["weight_lb"] = pd.NA

    # birth_year
    if "birth_date" in pm.columns:
        print("[player_physical] INFO: parsing birth_year from 'birth_date' ...")
        pm["birth_year"] = pm["birth_date"].apply(parse_birth_year)
    else:
        print("[player_physical] WARNING: no birth_date column; birth_year will be NaN")
        pm["birth_year"] = pd.NA

    # experience: if from_year/to_year exist, derive it; else keep whatever we have or NaN
    if "from_year" in pm.columns and "to_year" in pm.columns:
        pm["experience"] = (
            pd.to_numeric(pm["to_year"], errors="coerce")
            - pd.to_numeric(pm["from_year"], errors="coerce")
            + 1
        )
    elif "experience" not in pm.columns:
        pm["experience"] = pd.NA

    # keep simplified player-level table
    pm_simple = pm[["person_id", "height_in", "weight_lb", "birth_year", "experience"]].copy()

    # 3) load player_season_index to attach seasons
    psi_fp = path(PROCESSED, "player_season_index.parquet")
    if not os.path.exists(psi_fp):
        raise SystemExit(
            f"[player_physical] ERROR: {psi_fp} not found. Run nba_players.py to build rosters first."
        )

    psi = pd.read_parquet(psi_fp)
    print(
        f"[player_physical] loaded player_season_index from {psi_fp}, "
        f"shape={psi.shape}"
    )

    # make sure merge keys are numeric
    psi["person_id"] = pd.to_numeric(psi["person_id"], errors="coerce").astype("Int64")
    psi["season"] = pd.to_numeric(psi["season"], errors="coerce").astype("Int64")

    # 4) merge physicals onto player-season index and compute age
    df = psi.merge(pm_simple, on="person_id", how="left")

    df["age"] = df["season"] - df["birth_year"]
    # tidy up columns
    out = df[["person_id", "season", "height_in", "weight_lb", "age", "experience"]].copy()

    # 5) save features
    os.makedirs(PROCESSED, exist_ok=True)
    out_fp = path(PROCESSED, "features_player_physical.parquet")
    out.to_parquet(out_fp, index=False)

    print(f"[player_physical] wrote {out_fp} rows={len(out):,}")
    print("[player_physical] non-null rates:")
    print(out.notna().mean().round(3))


if __name__ == "__main__":
    run()