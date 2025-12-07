# 2_data_preparation/src/injury_risk/features/per_game_add_position_clusters.py

import os
import sys

# --- bootstrap so it works via "python file.py" ---
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
print("[per_game_add_position_clusters] module loaded", flush=True)

import pandas as pd

from injury_risk.utils import path, PROCESSED, INTERIM, ensure_dirs


def load_players_master() -> pd.DataFrame:
    """
    Load players_master with position_main, preferring CSV (which we know has it).
    Returns columns: person_id, position_main (+ some position flags later).
    """
    ensure_dirs()

    parq = path(INTERIM, "players_master.parquet")
    csv = path(INTERIM, "players_master.csv")

    df = None

    # 1) Prefer CSV – it has the clean columns (height_raw, weight_raw, birth_date, position_main, etc.)
    if os.path.exists(csv):
        print(f"[per_game_add_position_clusters] loading players_master from CSV: {csv}", flush=True)
        df = pd.read_csv(csv)
    elif os.path.exists(parq):
        print(f"[per_game_add_position_clusters] loading players_master from PARQUET: {parq}", flush=True)
        df = pd.read_parquet(parq)
    else:
        raise FileNotFoundError(
            f"players_master not found in {csv} or {parq}. "
            "Run nba_players.py first."
        )

    print(f"[per_game_add_position_clusters] players_master shape: {df.shape}", flush=True)
    print(f"[per_game_add_position_clusters] players_master columns: {list(df.columns)}", flush=True)

    if "person_id" not in df.columns:
        raise ValueError("players_master missing 'person_id' column")

    # If no position_main, try to infer from other position-like columns
    if "position_main" not in df.columns:
        pos_col = None
        for c in ["position", "POSITION", "pos", "POSITION_MAIN"]:
            if c in df.columns:
                pos_col = c
                break

        if pos_col is None:
            raise ValueError(
                "players_master has no 'position_main' or raw position column "
                f"(columns={list(df.columns)})"
            )
        else:
            print(f"[per_game_add_position_clusters] using '{pos_col}' as position_main", flush=True)
            df["position_main"] = df[pos_col]

    out = df[["person_id", "position_main"]].drop_duplicates(subset=["person_id"])
    print(f"[per_game_add_position_clusters] players_master unique (person_id) shape: {out.shape}", flush=True)
    return out


def normalize_position_bucket(pos: str) -> str | None:
    """
    Map raw position_main strings into coarse buckets:
      G   = pure guard
      F   = pure forward
      C   = pure center
      GF  = guard/forward hybrid (wings like SG/SF, G-F)
      FC  = forward/center hybrid (PF/C)
      GC  = guard/center hybrid (rare; treat as guard+big)
    """
    if not isinstance(pos, str):
        return None

    s = pos.upper().strip()

    is_guard = "GUARD" in s or s in {"G", "PG", "SG"}
    is_forward = "FORWARD" in s or s in {"F", "SF", "PF"}
    is_center = "CENTER" in s or s in {"C"}

    # Handle common composite forms
    if "-" in s or "/" in s:
        parts = s.replace("/", "-").split("-")
        parts = [p.strip() for p in parts if p.strip()]

        if any("GUARD" in p or p in {"G", "PG", "SG"} for p in parts) and \
           any("FORWARD" in p or p in {"F", "SF", "PF"} for p in parts):
            return "GF"
        if any("FORWARD" in p or p in {"F", "SF", "PF"} for p in parts) and \
           any("CENTER" in p or p in {"C"} for p in parts):
            return "FC"
        if any("GUARD" in p or p in {"G", "PG", "SG"} for p in parts) and \
           any("CENTER" in p or p in {"C"} for p in parts):
            return "GC"

    # Pure single-role
    if is_guard and not is_forward and not is_center:
        return "G"
    if is_forward and not is_guard and not is_center:
        return "F"
    if is_center and not is_guard and not is_forward:
        return "C"

    # Fallbacks for text like "Guard-Forward"
    if "GUARD" in s and "FORWARD" in s:
        return "GF"
    if "FORWARD" in s and "CENTER" in s:
        return "FC"
    if "GUARD" in s and "CENTER" in s:
        return "GC"

    return None


def add_position_clusters():
    ensure_dirs()

    # 1) Load per_game_next7 (already enriched with risk features)
    pg_fp = path(PROCESSED, "per_game_next7.parquet")
    print(f"[per_game_add_position_clusters] loading per_game_next7 from {pg_fp}", flush=True)
    pg = pd.read_parquet(pg_fp)
    print(f"[per_game_add_position_clusters] per_game_next7 shape: {pg.shape}", flush=True)

    if "person_id" not in pg.columns:
        raise ValueError("per_game_next7 is missing 'person_id' column.")

    # 2) Load players_master with positions (CSV preferred)
    pm = load_players_master()

    # 3) Normalize positions into buckets
    pm["pos_bucket"] = pm["position_main"].apply(normalize_position_bucket)

    # 4) ESPN-style overlapping clusters:
    pm["is_guard_cluster"] = pm["pos_bucket"].isin(["G", "GF", "GC"])
    pm["is_wing_cluster"] = pm["pos_bucket"].isin(["GF", "F"])
    pm["is_forward_cluster"] = pm["pos_bucket"].isin(["F", "FC"])
    pm["is_big_cluster"] = pm["pos_bucket"].isin(["FC", "C"])

    keep_cols = [
        "person_id",
        "position_main",
        "pos_bucket",
        "is_guard_cluster",
        "is_wing_cluster",
        "is_forward_cluster",
        "is_big_cluster",
    ]
    pm_small = pm[keep_cols].drop_duplicates(subset=["person_id"])

    # 5) Merge onto per_game_next7
    merged = pg.merge(pm_small, on="person_id", how="left")

    # 6) Report coverage
    n_total = len(merged)
    n_with_bucket = merged["pos_bucket"].notna().sum()
    print(
        f"[per_game_add_position_clusters] pos_bucket non-null: {n_with_bucket} / {n_total} "
        f"({n_with_bucket / n_total:.3f})",
        flush=True,
    )

    for col in ["is_guard_cluster", "is_wing_cluster", "is_forward_cluster", "is_big_cluster"]:
        if col in merged.columns:
            rate = merged[col].fillna(False).mean()
            print(f"[per_game_add_position_clusters] fraction in {col}: {rate:.3f}", flush=True)

    # 7) Save back to per_game_next7
    out_fp = pg_fp  # overwrite in place
    merged.to_parquet(out_fp, index=False)
    print(f"[per_game_add_position_clusters] wrote {out_fp} rows={len(merged):,}", flush=True)


if __name__ == "__main__":
    add_position_clusters()
