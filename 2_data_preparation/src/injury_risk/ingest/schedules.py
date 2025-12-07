# 2_data_preparation/src/injury_risk/ingest/schedules.py
#
# Recompute per-team, per-season travel miles using only schedule info
# and a robust mapping from team strings to arena coordinates.
#
# Input:  1_datasets/interim/schedules_enriched.parquet
#   required columns: date, season, team, opp, home_away
#
# Output: 1_datasets/interim/schedules_enriched.parquet (overwritten)
#   new/updated columns:
#       game_lat, game_lon, prev_lat, prev_lon, travel_miles

import os
import sys
import numpy as np
import pandas as pd

# --- bootstrap injury_risk.utils ---
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.append(ROOT)

from injury_risk.utils import INTERIM, ensure_dirs, path  # noqa: E402

# ---------------------------------------------------------------------
# Hard-coded arena coordinates, keyed by:
#   - 3-letter codes (ATL, BOS, BRK, CHO, etc.)
#   - common alt codes (BKN, CHA, NOH, NOK, etc.)
#   - full team names (ATLANTA HAWKS, BROOKLYN NETS, ...)
# Everything is stored UPPERCASE; we will uppercase schedule strings
# before lookup.
# ---------------------------------------------------------------------
TEAM_COORDS = {
    # Atlanta
    "ATL": (33.7573, -84.3963),
    "ATLANTA HAWKS": (33.7573, -84.3963),

    # Boston
    "BOS": (42.3662, -71.0621),
    "BOSTON CELTICS": (42.3662, -71.0621),

    # Brooklyn / New Jersey
    "BRK": (40.6826, -73.9754),
    "BKN": (40.6826, -73.9754),
    "BROOKLYN NETS": (40.6826, -73.9754),
    "NJN": (40.6826, -73.9754),
    "NEW JERSEY NETS": (40.6826, -73.9754),

    # Chicago
    "CHI": (41.8807, -87.6742),
    "CHICAGO BULLS": (41.8807, -87.6742),

    # Cleveland
    "CLE": (41.4965, -81.6882),
    "CLEVELAND CAVALIERS": (41.4965, -81.6882),

    # Dallas
    "DAL": (32.7905, -96.8104),
    "DALLAS MAVERICKS": (32.7905, -96.8104),

    # Denver
    "DEN": (39.7487, -105.0076),
    "DENVER NUGGETS": (39.7487, -105.0076),

    # Detroit
    "DET": (42.3410, -83.0550),
    "DETROIT PISTONS": (42.3410, -83.0550),

    # Golden State
    "GSW": (37.7680, -122.3877),
    "GOLDEN STATE WARRIORS": (37.7680, -122.3877),
    "SFW": (37.7680, -122.3877),
    "PHW": (37.7680, -122.3877),

    # Houston
    "HOU": (29.7508, -95.3621),
    "HOUSTON ROCKETS": (29.7508, -95.3621),

    # Indiana
    "IND": (39.7640, -86.1555),
    "INDIANA PACERS": (39.7640, -86.1555),

    # LA Clippers
    "LAC": (34.0430, -118.2673),
    "LOS ANGELES CLIPPERS": (34.0430, -118.2673),

    # LA Lakers
    "LAL": (34.0430, -118.2673),
    "LOS ANGELES LAKERS": (34.0430, -118.2673),

    # Memphis
    "MEM": (35.1382, -90.0506),
    "MEMPHIS GRIZZLIES": (35.1382, -90.0506),

    # Miami
    "MIA": (25.7814, -80.1870),
    "MIAMI HEAT": (25.7814, -80.1870),

    # Milwaukee
    "MIL": (43.0451, -87.9172),
    "MILWAUKEE BUCKS": (43.0451, -87.9172),

    # Minnesota
    "MIN": (44.9795, -93.2760),
    "MINNESOTA TIMBERWOLVES": (44.9795, -93.2760),

    # New Orleans / Charlotte franchise history shenanigans
    "NOP": (29.9489, -90.0821),
    "NOH": (29.9489, -90.0821),
    "NOK": (29.9489, -90.0821),
    "NEW ORLEANS PELICANS": (29.9489, -90.0821),
    "NEW ORLEANS HORNETS": (29.9489, -90.0821),

    # New York
    "NYK": (40.7505, -73.9934),
    "NEW YORK KNICKS": (40.7505, -73.9934),

    # Oklahoma City / Seattle
    "OKC": (35.4634, -97.5151),
    "SEA": (47.6221, -122.3557),
    "OKLAHOMA CITY THUNDER": (35.4634, -97.5151),
    "SEATTLE SUPERSONICS": (47.6221, -122.3557),

    # Orlando
    "ORL": (28.5392, -81.3839),
    "ORLANDO MAGIC": (28.5392, -81.3839),

    # Philadelphia
    "PHI": (39.9012, -75.1719),
    "PHILADELPHIA 76ERS": (39.9012, -75.1719),
    "PHILA": (39.9012, -75.1719),

    # Phoenix
    "PHO": (33.4457, -112.0712),
    "PHX": (33.4457, -112.0712),
    "PHOENIX SUNS": (33.4457, -112.0712),

    # Portland
    "POR": (45.5324, -122.6679),
    "PORTLAND TRAIL BLAZERS": (45.5324, -122.6679),

    # Sacramento
    "SAC": (38.5802, -121.4997),
    "SACRAMENTO KINGS": (38.5802, -121.4997),

    # San Antonio
    "SAS": (29.4270, -98.4375),
    "SAN ANTONIO SPURS": (29.4270, -98.4375),

    # Toronto
    "TOR": (43.6435, -79.3791),
    "TORONTO RAPTORS": (43.6435, -79.3791),

    # Utah
    "UTA": (40.7683, -111.9011),
    "UTAH JAZZ": (40.7683, -111.9011),

    # Washington
    "WAS": (38.8981, -77.0209),
    "WSB": (38.8981, -77.0209),
    "CAPS": (38.8981, -77.0209),
    "WASHINGTON WIZARDS": (38.8981, -77.0209),

    # Charlotte – Basketball-Reference uses CHO
    "CHO": (35.2252, -80.8392),
    "CHA": (35.2252, -80.8392),
    "CHARLOTTE HORNETS": (35.2252, -80.8392),
}


def haversine_miles(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points (arrays) in miles."""
    R = 3958.8  # miles

    lat1_rad = np.radians(lat1)
    lat2_rad = np.radians(lat2)
    dlat = lat2_rad - lat1_rad
    dlon = np.radians(lon2 - lon1)

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


def infer_is_home(home_away: pd.Series) -> pd.Series:
    """
    Robustly infer "is home" from home_away column.

    Handles:
      - Basketball-reference style: '' (home), '@' (away)
      - Encodings like 'H', 'A'
      - Encodings like 'HOME', 'AWAY'
    """
    ha = home_away.fillna("").astype(str).str.strip()
    hau = ha.str.upper()

    # Start assuming home if empty string
    is_home = hau.eq("")

    # Explicit home markers
    home_mask = hau.isin(["H", "HOME"])
    is_home = is_home | home_mask

    # Explicit away markers
    away_mask = hau.str.contains("@") | hau.isin(["A", "AWAY", "ROAD"])
    is_home[away_mask] = False

    return is_home


def pick_code(value: str) -> str | None:
    """
    Given a raw team string, try to map it to a key in TEAM_COORDS.
    - Uppercase exact match first.
    - Then try first 3 characters (e.g., 'ATLANTA HAWKS' -> 'ATL').
    """
    if value is None:
        return None
    v = str(value).strip()
    if not v:
        return None
    u = v.upper()

    # exact match
    if u in TEAM_COORDS:
        return u

    # try 3-letter prefix (for full names, etc.)
    if len(u) >= 3:
        prefix = u[:3]
        if prefix in TEAM_COORDS:
            return prefix

    return None


def row_lookup_code(row: pd.Series, cols: list[str]) -> str | None:
    """
    Try several columns in order (e.g. ['team_code', 'team', 'team_name'])
    and return the first value that can be mapped to TEAM_COORDS.
    """
    for c in cols:
        if c in row and pd.notna(row[c]):
            code = pick_code(row[c])
            if code is not None:
                return code
    return None


def run():
    ensure_dirs()

    sch_fp = path(INTERIM, "schedules_enriched.parquet")
    if not os.path.exists(sch_fp):
        raise SystemExit(
            f"[schedules] base schedule not found at {sch_fp} — "
            f"run build_schedules_bref.py first."
        )

    sch = pd.read_parquet(sch_fp)
    print(f"[schedules] loaded base schedule: {sch_fp} shape={sch.shape}")

    required = ["date", "season", "team", "opp", "home_away"]
    missing = [c for c in required if c not in sch.columns]
    if missing:
        raise SystemExit(f"[schedules] missing required columns: {missing}")

    sch = sch.copy()
    sch["date"] = pd.to_datetime(sch["date"], errors="coerce")
    sch["season"] = pd.to_numeric(sch["season"], errors="coerce").astype("Int64")

    print("[schedules] home_away distribution (top 10):")
    print(sch["home_away"].value_counts(dropna=False).head(10))

    # Drop any existing travel-related cols so we don't mix old/new
    for col in ["game_lat", "game_lon", "prev_lat", "prev_lon", "travel_miles"]:
        if col in sch.columns:
            sch.drop(columns=[col], inplace=True)

    sch["is_home"] = infer_is_home(sch["home_away"])

    # Determine which columns we will use as candidates for code lookup
    team_cols = [c for c in ["team_code", "team", "team_name"] if c in sch.columns]
    opp_cols = [c for c in ["opp_code", "opp", "opp_name"] if c in sch.columns]

    print(f"[schedules] team code candidate columns: {team_cols}")
    print(f"[schedules] opp  code candidate columns: {opp_cols}")

    # Diagnostics: how many candidate strings actually match TEAM_COORDS
    candidate_values = set()
    for c in team_cols:
        vals = (
            sch[c]
            .dropna()
            .astype(str)
            .str.strip()
            .str.upper()
            .unique()
        )
        candidate_values.update(vals)

    hits = [v for v in candidate_values if v in TEAM_COORDS]
    misses = [v for v in candidate_values if v not in TEAM_COORDS]

    print(f"[schedules] distinct team-like values: {len(candidate_values)}")
    print(f"[schedules] values that match TEAM_COORDS keys: {len(hits)}")
    print("[schedules] sample hits:", hits[:10])
    print("[schedules] sample misses:", misses[:10])

    # Compute game_lat/game_lon based on home/away and mapped codes
    def row_game_coords(row: pd.Series):
        team_code = row_lookup_code(row, team_cols)
        opp_code = row_lookup_code(row, opp_cols)

        if row["is_home"]:
            code = team_code
        else:
            code = opp_code

        if code is None:
            return np.nan, np.nan

        lat, lon = TEAM_COORDS.get(code, (np.nan, np.nan))
        return lat, lon

    coords = sch.apply(
        lambda r: pd.Series(row_game_coords(r), index=["game_lat", "game_lon"]),
        axis=1,
    )
    sch = pd.concat([sch, coords], axis=1)

    n_with_coords = sch["game_lat"].notna().sum()
    print(f"[schedules] games with non-null game_lat/game_lon: {int(n_with_coords)} / {len(sch)}")

    # Per-team-season travel computation, grouped by 'team' + 'season'
    def per_team_season(group: pd.DataFrame) -> pd.DataFrame:
        g = group.sort_values("date").copy()

        lat = pd.to_numeric(g["game_lat"], errors="coerce")
        lon = pd.to_numeric(g["game_lon"], errors="coerce")

        prev_lat = lat.shift(1)
        prev_lon = lon.shift(1)

        travel = pd.Series(0.0, index=g.index, dtype="float64")

        mask = lat.notna() & prev_lat.notna()
        if mask.any():
            travel_vals = haversine_miles(
                prev_lat[mask].to_numpy(),
                prev_lon[mask].to_numpy(),
                lat[mask].to_numpy(),
                lon[mask].to_numpy(),
            )
            travel.loc[mask] = travel_vals

        g["prev_lat"] = prev_lat
        g["prev_lon"] = prev_lon
        g["travel_miles"] = travel

        return g

    sch = (
        sch
        .groupby(["team", "season"], group_keys=False)
        .apply(per_team_season)
        .reset_index(drop=True)
    )

    positive = sch.loc[sch["travel_miles"] > 0, "travel_miles"]
    if positive.empty:
        print("[schedules] travel_miles summary (non-zero only): STILL ALL ZERO.")
        print("  -> That means our home/away logic still isn't right.")
        print("     Check the 'home_away distribution' printed above, and we can")
        print("     adjust infer_is_home() to match your exact encoding.")
    else:
        print("[schedules] travel_miles summary (non-zero only):")
        print(positive.describe())

    out_fp = path(INTERIM, "schedules_enriched.parquet")
    sch.to_parquet(out_fp, index=False)
    print(f"[schedules] wrote {out_fp} {len(sch)}")


if __name__ == "__main__":
    run()