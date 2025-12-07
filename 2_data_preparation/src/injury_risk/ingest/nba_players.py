# --- bootstrap so it works via "python file.py" and prints immediately ---
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
print("[nba_players] module loaded", flush=True)

import argparse
import time
from typing import List, Optional

import pandas as pd

from injury_risk.utils import ensure_dirs, path, INTERIM, PROCESSED

# -------- Config --------
SLEEP_SEC = 0.6  # be polite to the API


# -------- Utilities --------
def save_parquet_or_csv(df: pd.DataFrame, fp: str) -> str:
    """
    Save to Parquet; if pyarrow/fastparquet is missing, fallback to CSV.
    Returns the final filepath used.
    """
    try:
        df.to_parquet(fp, index=False)
        return fp
    except Exception as e:
        alt = os.path.splitext(fp)[0] + ".csv"
        print(f"[warn] parquet save failed ({e}); falling back to CSV: {alt}", flush=True)
        df.to_csv(alt, index=False)
        return alt


def season_label(y: int) -> str:
    """nba_api expects '2018-19' format given label year 2019."""
    return f"{y-1}-{str(y)[-2:]}"


def parse_label_year_from_str(s: str) -> Optional[int]:
    """
    Convert season strings like '2018-19' to 2019 (label year).
    Returns None if not parseable.
    """
    try:
        tail = str(s).split("-")[-1]
        yr = int(tail) + 2000
        return yr
    except Exception:
        return None


def _try_import_nba_api():
    """
    Try to import nba_api components.
    Returns:
      static_players, static_teams, commonteamroster, commonallplayers, commonplayerinfo
    or all None on failure.
    """
    try:
        from nba_api.stats.static import players as static_players
        from nba_api.stats.static import teams as static_teams
        from nba_api.stats.endpoints import (
            commonteamroster,
            commonallplayers,
            commonplayerinfo,
        )
        return static_players, static_teams, commonteamroster, commonallplayers, commonplayerinfo
    except Exception as e:
        print(f"[warn] nba_api not available ({e}); using fallback.", flush=True)
        return None, None, None, None, None


# -------- Fallbacks (no internet / API blocked) --------
def fallback_players_master_from_injuries() -> pd.DataFrame:
    """
    Build a minimal players master from injuries if nba_api is unavailable.
    Produces columns: person_id, full_name, is_active, from_year, to_year
    """
    inj_parq = path(INTERIM, "injuries.parquet")
    if not os.path.exists(inj_parq):
        print("[fallback] injuries.parquet missing → building from raw CSV...", flush=True)
        from injury_risk.ingest.kaggle_injuries import run as inj_run
        inj_run()
    inj = pd.read_parquet(inj_parq)
    players = inj["player"].dropna().drop_duplicates().sort_values().to_frame("full_name")
    players["person_id"] = players["full_name"].str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True)
    players["is_active"] = None
    players["from_year"] = None
    players["to_year"] = None
    return players[["person_id", "full_name", "is_active", "from_year", "to_year"]]


def fallback_player_season_index_from_injuries() -> pd.DataFrame:
    """
    Build a minimal player-season index from injuries only (no teams).
    Produces columns: person_id, season
    """
    inj = pd.read_parquet(path(INTERIM, "injuries.parquet"))
    psi = (
        inj[["player", "Season"]]
        .rename(columns={"player": "full_name", "Season": "season"})
        .dropna()
        .drop_duplicates()
    )
    psi["person_id"] = psi["full_name"].str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True)
    return psi[["person_id", "season"]].sort_values(["person_id", "season"]).reset_index(drop=True)


# -------- Main NBA API-backed builders --------
def feet_inches_to_inches(s: str) -> Optional[int]:
    if not isinstance(s, str) or "-" not in s:
        return None
    try:
        ft, inch = s.split("-")
        return int(ft) * 12 + int(inch)
    except Exception:
        return None


def fetch_players_master(static_players, commonallplayers, commonplayerinfo, start_year: int, end_year: int) -> pd.DataFrame:
    """
    Robust players master:
      - Base: static_players.get_players() → id/full_name/first_name/last_name/is_active
      - Augment: CommonAllPlayers → FROM_YEAR / TO_YEAR
      - Enrich: CommonPlayerInfo → HEIGHT, WEIGHT, BIRTHDATE, POSITION
    """
    sp = pd.DataFrame(static_players.get_players())

    # Normalize id column
    if "id" in sp.columns:
        sp.rename(columns={"id": "person_id"}, inplace=True)

    keep = [c for c in ["person_id", "full_name", "first_name", "last_name", "is_active"] if c in sp.columns]
    sp = sp[keep].copy()

    # Try to augment from_year/to_year via CommonAllPlayers
    fy_ty = pd.DataFrame()
    if commonallplayers is not None:
        try:
            cap = commonallplayers.CommonAllPlayers(is_only_current_season=0, timeout=30)
            df = cap.get_data_frames()[0]
            rename = {"PERSON_ID": "person_id", "FROM_YEAR": "from_year", "TO_YEAR": "to_year"}
            for k, v in rename.items():
                if k in df.columns:
                    df.rename(columns={k: v}, inplace=True)
            fy_ty = df[[c for c in ["person_id", "from_year", "to_year"] if c in df.columns]].copy()
            fy_ty["person_id"] = pd.to_numeric(fy_ty["person_id"], errors="coerce").astype("Int64")
        except Exception as e:
            print(f"[warn] CommonAllPlayers failed: {e}", flush=True)

    if not fy_ty.empty and "person_id" in sp.columns:
        sp["person_id"] = pd.to_numeric(sp["person_id"], errors="coerce").astype("Int64")
        sp = sp.merge(fy_ty, on="person_id", how="left")

    # Ensure presence of from_year/to_year
    for c in ["from_year", "to_year"]:
        if c not in sp.columns:
            sp[c] = None

    # --- Enrich with physical bio from CommonPlayerInfo ---
    phys_rows = []
    if commonplayerinfo is not None:
        candidates = sp.copy()

        if "from_year" in candidates.columns and "to_year" in candidates.columns:
            candidates["from_year_num"] = pd.to_numeric(candidates["from_year"], errors="coerce")
            candidates["to_year_num"] = pd.to_numeric(candidates["to_year"], errors="coerce")
            mask = (
                (candidates["to_year_num"].isna() | (candidates["to_year_num"] >= start_year - 1))
                & (candidates["from_year_num"].isna() | (candidates["from_year_num"] <= end_year))
            )
            candidates = candidates[mask].copy()

        pids = candidates["person_id"].dropna().unique().tolist()
        print(f"[players_master] enriching bio via CommonPlayerInfo for {len(pids)} players...", flush=True)

        for i, pid in enumerate(pids, start=1):
            try:
                info = commonplayerinfo.CommonPlayerInfo(player_id=int(pid), timeout=30).get_data_frames()[0]
                h_raw = info.get("HEIGHT")
                w_raw = info.get("WEIGHT")
                bdate = info.get("BIRTHDATE")
                pos = info.get("POSITION")

                phys_rows.append({
                    "person_id": int(pid),
                    "height_raw": h_raw,
                    "height_in": feet_inches_to_inches(h_raw),
                    "weight_raw": w_raw,
                    "weight_lb": pd.to_numeric(w_raw, errors="coerce"),
                    "birth_date": bdate,
                    "position_main": pos,
                })
            except Exception:
                # don't crash on a single player
                pass

            if i % 100 == 0:
                print(f"  ...{i} players processed", flush=True)
            time.sleep(SLEEP_SEC)

    phys_df = pd.DataFrame(phys_rows)
    if not phys_df.empty:
        phys_df["person_id"] = pd.to_numeric(phys_df["person_id"], errors="coerce").astype("Int64")
        sp = sp.merge(phys_df, on="person_id", how="left")

    return sp


def fetch_team_roster(commonteamroster, team_id: int, season_str: str) -> pd.DataFrame:
    """
    Fetch roster for one team+season with robust column normalization.
    Always returns columns person_id, team_id, full_name, number, position, season.
    """
    try:
        resp = commonteamroster.CommonTeamRoster(team_id=team_id, season=season_str, timeout=30)
        df = resp.get_data_frames()[0].copy()

        rename = {
            "PLAYER": "full_name",
            "PLAYER_ID": "person_id",
            "TEAM_ID": "team_id",
            "NUM": "number",
            "POSITION": "position",
            "BIRTH_DATE": "birth_date",
            "AGE": "age",
            "HT": "height",
            "WT": "weight",
            "EXP": "experience",
            "SCHOOL": "school",
        }
        df.rename(columns={k: v for k, v in rename.items() if k in df.columns}, inplace=True)

        if "team_id" not in df.columns:
            df["team_id"] = int(team_id)
        if "person_id" in df.columns:
            df["person_id"] = pd.to_numeric(df["person_id"], errors="coerce").astype("Int64")
        else:
            df["person_id"] = pd.Series(dtype="Int64")

        if "number" not in df.columns:
            df["number"] = None
        if "position" not in df.columns:
            df["position"] = None

        df["season"] = season_str
        return df
    except Exception as e:
        print(f"[warn] roster failed team_id={team_id} season={season_str}: {e}", flush=True)
        return pd.DataFrame(columns=["person_id", "team_id", "full_name", "number", "position", "season"])


def fetch_player_season_index(static_teams, commonteamroster, start_year: int, end_year: int) -> pd.DataFrame:
    teams = pd.DataFrame(static_teams.get_teams())
    out_rows: List[pd.DataFrame] = []

    for label_year in range(start_year, end_year + 1):
        season_str = season_label(label_year)
        print(f"[roster] season {label_year} ({season_str})", flush=True)
        parts = []
        for _, t in teams.iterrows():
            tid = int(t["id"])
            df = fetch_team_roster(commonteamroster, tid, season_str)
            if not df.empty:
                df["team_abbreviation"] = t.get("abbreviation", None)
                parts.append(df)
            time.sleep(SLEEP_SEC)

        if parts:
            season_df = pd.concat(parts, ignore_index=True)
            os.makedirs(INTERIM, exist_ok=True)
            fp = path(INTERIM, f"team_rosters_{label_year}.parquet")
            written = save_parquet_or_csv(season_df, fp)
            print(f"[roster] wrote {written} rows={len(season_df):,}", flush=True)
            out_rows.append(season_df)

    if not out_rows:
        return pd.DataFrame(columns=["person_id", "season", "team_id", "team_abbreviation", "position", "number"])

    all_df = pd.concat(out_rows, ignore_index=True)

    for col, default in [
        ("person_id", pd.NA),
        ("season", pd.NA),
        ("team_id", pd.NA),
        ("team_abbreviation", None),
        ("position", None),
        ("number", None),
    ]:
        if col not in all_df.columns:
            all_df[col] = default

    idx = all_df[["person_id", "season", "team_id", "team_abbreviation", "position", "number"]].copy()
    idx["season"] = idx["season"].apply(parse_label_year_from_str).astype("Int64")
    idx["person_id"] = pd.to_numeric(idx["person_id"], errors="coerce").astype("Int64")
    idx["team_id"] = pd.to_numeric(idx["team_id"], errors="coerce").astype("Int64")

    return idx.sort_values(["person_id", "season"]).reset_index(drop=True)


# -------- Orchestration --------
def run(start: int, end: int):
    print(f"[start] building players & rosters  start={start} end={end}", flush=True)
    ensure_dirs()

    static_players, static_teams, commonteamroster, commonallplayers, commonplayerinfo = _try_import_nba_api()

    # 1) players_master
    if static_players is not None:
        master = fetch_players_master(static_players, commonallplayers, commonplayerinfo, start, end)
        print(f"[players_master] loaded from nba_api: {len(master):,} rows", flush=True)
    else:
        master = fallback_players_master_from_injuries()
        print(f"[players_master] built from injuries fallback: {len(master):,} rows", flush=True)

    os.makedirs(INTERIM, exist_ok=True)
    master_fp = path(INTERIM, "players_master.parquet")
    written_master = save_parquet_or_csv(master, master_fp)
    print(f"[players_master] wrote {written_master}", flush=True)

    # 2) player_season_index
    if static_teams is not None and commonteamroster is not None:
        psi = fetch_player_season_index(static_teams, commonteamroster, start, end)
    else:
        psi = fallback_player_season_index_from_injuries()

    os.makedirs(PROCESSED, exist_ok=True)
    psi_fp = path(PROCESSED, "player_season_index.parquet")
    written_psi = save_parquet_or_csv(psi, psi_fp)
    print(f"[player_season_index] wrote {written_psi} rows={len(psi):,}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2016)
    ap.add_argument("--end", type=int, default=2025)
    a = ap.parse_args()
    run(a.start, a.end)