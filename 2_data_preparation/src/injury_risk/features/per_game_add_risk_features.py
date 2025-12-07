# --- bootstrap so it works via "python file.py" and prints immediately ---
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass
print("[per_game_add_risk] module loaded", flush=True)

import pandas as pd

from injury_risk.utils import path, PROCESSED, ensure_dirs


def _cast_keys(df: pd.DataFrame, label: str) -> pd.DataFrame:
    """
    Ensure person_id and season are Int64 so we can merge safely.
    """
    for col in ("person_id", "season"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
        else:
            print(f"[per_game_add_risk] WARNING: {label} missing column {col}", flush=True)
    return df


def main() -> None:
    ensure_dirs()

    # 1) Load base per-game dataset
    base_fp = path(PROCESSED, "per_game_dataset.parquet")
    print(f"[per_game_add_risk] loading base per_game_dataset from {base_fp} ...", flush=True)
    base = pd.read_parquet(base_fp)
    print(f"[per_game_add_risk] base shape: {base.shape}", flush=True)

    base = _cast_keys(base, "per_game_dataset")

    # 2) Load player physical features (season-level)
    phys_fp = path(PROCESSED, "features_player_physical.parquet")
    print(f"[per_game_add_risk] loading physical features from {phys_fp} ...", flush=True)
    phys = pd.read_parquet(phys_fp)
    print(f"[per_game_add_risk] phys shape: {phys.shape}", flush=True)

    phys = _cast_keys(phys, "features_player_physical")

    phys_cols = [
        c
        for c in [
            "person_id",
            "season",
            "height_in",
            "weight_lb",
            "age",
            "experience",
        ]
        if c in phys.columns
    ]
    phys = phys[phys_cols].drop_duplicates(["person_id", "season"])

    # 3) Load prior-injury features (season-level)
    prior_fp = path(PROCESSED, "features_prior_injuries.parquet")
    print(f"[per_game_add_risk] loading prior injury features from {prior_fp} ...", flush=True)
    prior = pd.read_parquet(prior_fp)
    print(f"[per_game_add_risk] prior shape: {prior.shape}", flush=True)

    prior = _cast_keys(prior, "features_prior_injuries")

    prior_cols = [
        c
        for c in [
            "person_id",
            "season",
            "prior_injured_any_1y",
            "prior_injury_events_1y",
            "prior_injured_any_3y",
            "prior_injury_events_3y",
            "prior_injury_count_career",
        ]
        if c in prior.columns
    ]
    prior = prior[prior_cols].drop_duplicates(["person_id", "season"])

    # 4) Merge everything per (person_id, season)
    print("[per_game_add_risk] merging physical features into per_game_dataset ...", flush=True)
    df = base.merge(phys, on=["person_id", "season"], how="left")

    print("[per_game_add_risk] merging prior injury features into per_game_dataset ...", flush=True)
    df = df.merge(prior, on=["person_id", "season"], how="left")

    print(f"[per_game_add_risk] final enriched shape: {df.shape}", flush=True)

    # 5) Quick non-null check on key new features
    check_cols = [
        "height_in",
        "weight_lb",
        "age",
        "experience",
        "prior_injured_any_1y",
        "prior_injury_events_1y",
        "prior_injured_any_3y",
        "prior_injury_events_3y",
        "prior_injury_count_career",
    ]
    for c in check_cols:
        if c in df.columns:
            nn = df[c].notna().mean()
            print(f"[per_game_add_risk] non-null rate {c}: {nn:0.3f}", flush=True)
        else:
            print(f"[per_game_add_risk] WARNING: column {c} not present after merge", flush=True)

    # 6) Overwrite per_game_dataset with enriched version
    out_fp = base_fp
    df.to_parquet(out_fp, index=False)
    print(f"[per_game_add_risk] wrote enriched per_game_dataset to {out_fp} rows={len(df):,}", flush=True)


if __name__ == "__main__":
    main()
