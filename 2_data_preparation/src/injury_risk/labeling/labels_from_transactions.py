# 2_data_preparation/src/injury_risk/labeling/labels_from_transactions.py
# Build player-season injury labels from transaction-style Kaggle injuries feed

import os
import re
import pandas as pd
from rapidfuzz import process, fuzz
from injury_risk.utils import path, INTERIM, PROCESSED

# -------------------- CONFIG --------------------
FUZZY_SCORE_CUTOFF = 84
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
NAME_RX = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-z]+){1,2})\b")
# ------------------------------------------------


def season_from_date(s):
    d = pd.to_datetime(s, errors="coerce")
    return (d.dt.year + (d.dt.month >= 7).astype("Int64")).astype("Int64")


def split_names(s):
    if pd.isna(s):
        return []
    t = str(s)
    t = re.sub(r"\([^)]*\)", "", t)
    t = re.sub(r"\s+and\s+|/|&", ",", t, flags=re.I)
    parts = [p.strip(" .") for p in re.split(r"[;,]", t) if p.strip()]
    return parts


def names_from_notes(notes: str) -> list[str]:
    if not isinstance(notes, str) or not notes:
        return []
    return [m.group(1) for m in NAME_RX.finditer(notes)]


def build_fuzzy_map(candidates: pd.Series, roster_names: list[str], score_cut=FUZZY_SCORE_CUTOFF):
    uniq = sorted({c for c in candidates if isinstance(c, str) and c})
    mapping = {}
    for raw in uniq:
        match = process.extractOne(
            raw, roster_names,
            scorer=fuzz.token_sort_ratio,
            score_cutoff=score_cut
        )
        mapping[raw] = match[0] if match else None
    return mapping


def run():

    # ---- load injuries ----
    inj_fp = path(INTERIM, "injuries.parquet")
    if not os.path.exists(inj_fp):
        from injury_risk.ingest.kaggle_injuries import run as build_inj
        build_inj()
    inj0 = pd.read_parquet(inj_fp)

    # normalize column names
    cols = {c.lower(): c for c in inj0.columns}
    date_col = cols.get("date")
    acquired_col = cols.get("acquired")
    relinquished_col = cols.get("relinquished")
    notes_col = cols.get("notes")

    if not date_col:
        raise SystemExit("[labels] injuries feed must include a date column.")

    inj = inj0[[date_col] + [c for c in [relinquished_col, acquired_col, notes_col] if c]].copy()
    inj.rename(columns={date_col: "date"}, inplace=True)
    inj["season"] = season_from_date(inj["date"])
    inj = inj.dropna(subset=["season"])

    # ---- explode candidates ----
    parts = []
    if relinquished_col:
        t = inj[["season", relinquished_col]].rename(columns={relinquished_col: "blob"})
        t["where"] = "Relinquished"
        parts.append(t)
    if acquired_col:
        t = inj[["season", acquired_col]].rename(columns={acquired_col: "blob"})
        t["where"] = "Acquired"
        parts.append(t)
    names_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["season", "blob", "where"])

    names_df["cand_list"] = names_df["blob"].apply(split_names)
    names_df = names_df.explode("cand_list").rename(columns={"cand_list": "candidate"}).dropna(subset=["candidate"])

    # add Notes names
    if notes_col:
        notes2 = inj[["season", notes_col]].rename(columns={notes_col: "notes"})
        notes2["cand_list"] = notes2["notes"].apply(names_from_notes)
        notes2 = notes2.explode("cand_list").rename(columns={"cand_list": "candidate"}).dropna(subset=["candidate"])
        notes2["where"] = "Notes"
        names_df = pd.concat([names_df[["season", "candidate", "where"]], notes2[["season", "candidate", "where"]]])

    # cleanup
    names_df = names_df[~names_df["candidate"].str.lower().isin(JUNK_LOWER)]
    names_df["candidate"] = names_df["candidate"].str.replace(r"[^A-Za-z0-9' .-]", "", regex=True).str.strip()
    names_df = names_df[names_df["candidate"].str.len() >= 3]

    # ---- roster ----
    master = pd.read_parquet(path(INTERIM, "players_master.parquet"))
    roster_names = sorted(master["full_name"].dropna().unique().tolist())

    # ---- fuzzy cache ----
    cache_fp = path(PROCESSED, "name_map.parquet")
    if os.path.exists(cache_fp):
        nm = pd.read_parquet(cache_fp)
        cache = dict(zip(nm["candidate"], nm["mapped"]))
    else:
        cache = {}

    new_cands = [c for c in names_df["candidate"].unique() if c not in cache and c not in ALIASES]
    if new_cands:
        mapping = build_fuzzy_map(pd.Series(new_cands), roster_names)
        cache.update(mapping)
        pd.DataFrame({"candidate": list(cache.keys()), "mapped": list(cache.values())}).to_parquet(cache_fp, index=False)

    # ---- apply mapping (ALIASES first) ----
    names_df["mapped_name"] = names_df["candidate"].map(ALIASES).fillna(names_df["candidate"].map(cache)).fillna(pd.NA)

    hit = names_df.dropna(subset=["mapped_name"]).copy()
    hit["person_id_fuzzy"] = hit["mapped_name"].str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True)

    # ---- merge with player_season_index but ADD names ----
    psi = pd.read_parquet(path(PROCESSED, "player_season_index.parquet")).copy()
    psi = psi.merge(master[["person_id", "full_name"]], on="person_id", how="left")

    psi["person_id_fuzzy"] = (
        psi["full_name"].fillna("").astype(str)
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
    )

    # ---- compute labels ----
    lab = (
        hit.groupby(["person_id_fuzzy", "season"], as_index=False)
           .size()
           .rename(columns={"size": "injury_events"})
    )
    lab["y_injured_any"] = (lab["injury_events"] > 0).astype(int)

    # ---- merge labels onto psi ----
    X = (
        psi.merge(lab, on=["person_id_fuzzy", "season"], how="left")
           .drop(columns=["person_id_fuzzy"])
           .copy()
    )
    X["injury_events"] = X["injury_events"].fillna(0).astype(int)
    X["y_injured_any"] = X["y_injured_any"].fillna(0).astype(int)

    # ---- save ----
    out_fp = path(PROCESSED, "labels_player_season.parquet")
    os.makedirs(PROCESSED, exist_ok=True)
    try:
        X.to_parquet(out_fp, index=False)
    except Exception:
        out_fp = path(PROCESSED, "labels_player_season.csv")
        X.to_csv(out_fp, index=False)

    # ---- diagnostics ----
    total_unique = names_df["candidate"].nunique()
    mapped_unique = hit["mapped_name"].nunique()
    hit_rate = mapped_unique / max(1, total_unique)

    print(f"[labels] wrote {out_fp} rows={len(X):,}")
    print(f"[labels] candidates: {len(names_df):,}  unique: {total_unique:,}  mapped: {mapped_unique:,}  hit_rate≈{hit_rate:.2%}")

    miss = names_df[names_df["mapped_name"].isna()]
    if not miss.empty:
        print("[labels] top unmapped examples:", miss["candidate"].value_counts().head(10).to_dict())


if __name__ == "__main__":
    run()