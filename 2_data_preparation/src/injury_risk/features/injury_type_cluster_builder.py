"""
injury_type_cluster_builder.py

Assign high-level injury-type clusters to each injury event.

Inputs (expected):
    1_datasets/interim/injuries.parquet   (with text/location fields such as:
        'Notes', 'injury_text', 'description', 'body_part', etc.)

Output:
    1_datasets/processed/injuries_with_type_clusters.parquet

Each row in the output has:
    - injury_type_cluster: one of { 'LE-ST', 'LE-JB', 'UB', 'CB', 'CI', None }
    - is_cluster_LE_ST, is_cluster_LE_JB, is_cluster_UB,
      is_cluster_CB, is_cluster_CI (0/1 flags)
"""

import os
import sys
from typing import Optional, List

import pandas as pd

# --- bootstrap repo root & utils import ---
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))  # repo root
SRC_PATH = os.path.join(ROOT, "2_data_preparation", "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from injury_risk.utils import path, INTERIM, PROCESSED, ensure_dirs  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Define injury clusters and keyword mapping
# ---------------------------------------------------------------------------

# Cluster codes:
#   LE-ST : Lower Extremity Soft Tissue
#   LE-JB : Lower Extremity Joint / Bone
#   UB    : Upper Body
#   CB    : Core / Back
#   CI    : Concussion / Illness
CLUSTER_CODES = ["LE-ST", "LE-JB", "UB", "CB", "CI"]

# Keyword → cluster mapping
KEYWORD_TO_CLUSTER = {
    # Lower extremity soft tissue
    "hamstring": "LE-ST",
    "groin": "LE-ST",
    "adductor": "LE-ST",
    "hip flexor": "LE-ST",
    "hip strain": "LE-ST",
    "quadriceps": "LE-ST",
    "quad": "LE-ST",
    "calf": "LE-ST",
    "achilles": "LE-ST",
    "thigh": "LE-ST",

    # Lower extremity joint / bone
    "ankle": "LE-JB",
    "knee": "LE-JB",
    "mcl": "LE-JB",
    "acl": "LE-JB",
    "meniscus": "LE-JB",
    "patella": "LE-JB",
    "foot": "LE-JB",
    "heel": "LE-JB",
    "toe": "LE-JB",
    "plantar fasciitis": "LE-JB",
    "tibia": "LE-JB",
    "fibula": "LE-JB",
    "stress fracture": "LE-JB",
    "ankle sprain": "LE-JB",

    # Upper body
    "shoulder": "UB",
    "wrist": "UB",
    "finger": "UB",
    "thumb": "UB",
    "hand": "UB",
    "elbow": "UB",
    "forearm": "UB",
    "bicep": "UB",
    "tricep": "UB",

    # Core / back
    "back": "CB",
    "lumbar": "CB",
    "spine": "CB",
    "spinal": "CB",
    "core": "CB",
    "abdominal": "CB",
    "abdomen": "CB",
    "oblique": "CB",
    "lower back": "CB",

    # Concussion / illness
    "concussion": "CI",
    "head injury": "CI",
    "head trauma": "CI",
    "illness": "CI",
    "flu": "CI",
    "non-covid illness": "CI",
    "covid": "CI",
    "respiratory": "CI",
    "infection": "CI",
}

# Priority if multiple clusters match
CLUSTER_PRIORITY = ["LE-ST", "LE-JB", "CB", "UB", "CI"]


# ---------------------------------------------------------------------------
# 2. Helper functions
# ---------------------------------------------------------------------------

def load_parquet_or_csv(fp_parquet: str) -> pd.DataFrame:
    """
    Try to load a parquet file; if missing, try the same path with .csv.
    """
    if os.path.exists(fp_parquet):
        return pd.read_parquet(fp_parquet)

    base, _ = os.path.splitext(fp_parquet)
    csv_path = base + ".csv"
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)

    raise FileNotFoundError(f"Neither {fp_parquet} nor {csv_path} exists")


def _case_insensitive_match(df: pd.DataFrame, candidates_lower: List[str]) -> List[str]:
    """
    Return the actual column names in df that match candidates (case-insensitive).
    """
    col_map = {c.lower(): c for c in df.columns}
    matched = []
    for cand in candidates_lower:
        if cand in col_map:
            matched.append(col_map[cand])
    return matched


def build_text_columns_list(df: pd.DataFrame) -> List[str]:
    """
    Choose which columns to use for free-text description, case-insensitive.

    In your injuries file, this will pick up 'Notes'.
    """
    candidates_lower = [
        "injury_text",
        "description",
        "detail",
        "details",
        "notes",        # will match 'Notes'
        "note",
        "comment",
        "status",
        "reason",
        "report",
        "source",
    ]
    return _case_insensitive_match(df, candidates_lower)


def build_location_columns_list(df: pd.DataFrame) -> List[str]:
    """
    Choose which columns might describe injury location/body part, case-insensitive.
    (You may not have these in your current injuries file; that's fine.)
    """
    candidates_lower = [
        "body_part",
        "bodypart",
        "location",
        "injury_location",
        "area",
        "site",
    ]
    return _case_insensitive_match(df, candidates_lower)


def combine_text(row: pd.Series, text_cols: List[str], loc_cols: List[str]) -> str:
    """
    Combine text + location fields into one string, lowercased.
    """
    parts = []
    for c in text_cols + loc_cols:
        if c in row and pd.notna(row[c]):
            val = str(row[c]).strip()
            if val:
                parts.append(val)
    if not parts:
        return ""
    return " ".join(parts).lower()


def assign_injury_cluster(text: str) -> Optional[str]:
    """
    Given a lowercased text string, assign one of the CLUSTER_CODES or None.
    """
    if not text:
        return None

    hits = set()
    for kw, cluster in KEYWORD_TO_CLUSTER.items():
        if kw in text:  # simple substring match
            hits.add(cluster)

    if not hits:
        return None

    if len(hits) == 1:
        return hits.pop()

    # multiple hits: apply priority
    for c in CLUSTER_PRIORITY:
        if c in hits:
            return c

    return sorted(hits)[0]


# ---------------------------------------------------------------------------
# 3. Main builder
# ---------------------------------------------------------------------------

def run() -> str:
    ensure_dirs()

    injuries_fp = path(INTERIM, "injuries.parquet")
    print(f"[injury_clusters] loading injuries from {injuries_fp} ...")
    df = load_parquet_or_csv(injuries_fp)
    print(f"[injury_clusters] input shape: {df.shape}")
    print(f"[injury_clusters] columns: {list(df.columns)}")

    # pick which columns to use to build text
    text_cols = build_text_columns_list(df)
    loc_cols = build_location_columns_list(df)
    print(f"[injury_clusters] using text columns: {text_cols}")
    print(f"[injury_clusters] using location columns: {loc_cols}")

    if not text_cols and not loc_cols:
        raise RuntimeError(
            "[injury_clusters] No suitable text/location columns found. "
            "You may need to rename or add candidates in build_text_columns_list() "
            "and build_location_columns_list()."
        )

    # build combined text field
    df["cluster_text"] = df.apply(
        lambda row: combine_text(row, text_cols, loc_cols), axis=1
    )

    # assign cluster
    df["injury_type_cluster"] = df["cluster_text"].apply(assign_injury_cluster)

    # create one-hot columns for each cluster
    for c in CLUSTER_CODES:
        col_name = f"is_cluster_{c.replace('-', '_')}"
        df[col_name] = (df["injury_type_cluster"] == c).astype(int)

    # diagnostics
    print("\n[injury_clusters] cluster distribution:")
    print(df["injury_type_cluster"].value_counts(dropna=False))

    print("\n[injury_clusters] one-hot sums:")
    onehot_cols = [f"is_cluster_{c.replace('-', '_')}" for c in CLUSTER_CODES]
    print(df[onehot_cols].sum())

    # save
    out_fp = path(PROCESSED, "injuries_with_type_clusters.parquet")
    os.makedirs(PROCESSED, exist_ok=True)
    df.to_parquet(out_fp, index=False)
    print(f"\n[injury_clusters] wrote {out_fp} rows={len(df):,}")

    return out_fp


if __name__ == "__main__":
    run()
