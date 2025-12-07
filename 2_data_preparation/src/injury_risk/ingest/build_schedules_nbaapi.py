import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
print("[build_schedules_nbaapi] module loaded", flush=True)

import argparse
import pandas as pd
from injury_risk.utils import ensure_dirs, path, RAW

# pip install nba_api
from nba_api.stats.endpoints import leaguegamelog

SLEEP_SEC = 0.5  # be polite

def season_label(label_year: int) -> str:
    # e.g., 2019 -> "2018-19" (nba_api format)
    return f"{label_year-1}-{str(label_year)[-2:]}"

def parse_home_away_and_opp(row):
    # MATCHUP examples: "BOS vs. NYK" (home), "BOS @ NYK" (away)
    m = str(row["MATCHUP"])
    if " vs. " in m:
        parts = m.split(" vs. ")
        team = parts[0]
        opp  = parts[1]
        ha = "H"
    elif " @ " in m:
        parts = m.split(" @ ")
        team = parts[0]
        opp  = parts[1]
        ha = "A"
    else:
        # fallback: assume home
        team = row.get("TEAM_ABBREVIATION", None)
        opp  = None
        ha   = "H"
    return team, opp, ha

def pull_season(label_year: int) -> pd.DataFrame:
    sl = season_label(label_year)
    # Regular Season
    rs = leaguegamelog.LeagueGameLog(season=sl, season_type_all_star="Regular Season", timeout=30).get_data_frames()[0]
    time.sleep(SLEEP_SEC)
    # Playoffs (optional, comment out if you want only regular season)
    try:
        po = leaguegamelog.LeagueGameLog(season=sl, season_type_all_star="Playoffs", timeout=30).get_data_frames()[0]
        time.sleep(SLEEP_SEC)
        df = pd.concat([rs, po], ignore_index=True)
    except Exception:
        df = rs

    # Normalize
    # Keep only the unique game entries per TEAM (schedule is per team)
    keep = ["TEAM_ABBREVIATION", "GAME_DATE", "MATCHUP"]
    df = df[keep].drop_duplicates()

    # Parse home/away/opponent from MATCHUP
    parsed = df.apply(parse_home_away_and_opp, axis=1, result_type="expand")
    parsed.columns = ["team_parsed", "opp", "home_away"]
    df = pd.concat([df.reset_index(drop=True), parsed], axis=1)

    # Choose team_abbr from parsed if present
    df["team"] = df["team_parsed"].fillna(df["TEAM_ABBREVIATION"])
    df["date"] = pd.to_datetime(df["GAME_DATE"], errors="coerce").dt.date.astype(str)
    df["season"] = label_year

    out = df[["date", "season", "team", "opp", "home_away"]].dropna(subset=["team", "opp"])
    # some historical abbreviations differences; harmonize a few common ones
    map_fix = {"BRK":"BKN", "PHO":"PHX", "CHO":"CHA"}
    out["team"] = out["team"].replace(map_fix)
    out["opp"]  = out["opp"].replace(map_fix)

    # Deduplicate by (date, team, opp) just in case
    out = out.drop_duplicates(["date","season","team","opp","home_away"]).reset_index(drop=True)
    return out

def run(start: int, end: int):
    ensure_dirs()
    out_dir = os.path.join(RAW, "schedules")
    os.makedirs(out_dir, exist_ok=True)
    for y in range(start, end+1):
        try:
            df = pull_season(y)
            fp = os.path.join(out_dir, f"season_{y}.csv")
            df.to_csv(fp, index=False)
            print(f"[season] wrote {fp} rows={len(df):,}", flush=True)
        except Exception as e:
            print(f"[warn] failed season {y}: {e}", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=2016)
    ap.add_argument("--end", type=int, default=2025)
    a = ap.parse_args()
    run(a.start, a.end)