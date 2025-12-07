import os
import sys
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

# --- make sure we can import injury_risk.utils ---
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))  # repo root from 4_data_analysis/baselines
SRC_PATH = os.path.join(ROOT, "2_data_preparation", "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from injury_risk.utils import path, PROCESSED  # noqa: E402


def load_dataset():
    # labels
    labels = pd.read_parquet(path(PROCESSED, "labels_player_season.parquet"))

    # schedule features
    sched = pd.read_parquet(path(PROCESSED, "features_schedule_team_level.parquet"))

    # physical features
    phys = pd.read_parquet(path(PROCESSED, "features_player_physical.parquet"))

    # prior injury features
    prior = pd.read_parquet(path(PROCESSED, "features_prior_injuries.parquet"))

    key = ["person_id", "season"]

    df = (
        labels
        .merge(
            sched[
                key
                + ["games", "b2b", "three_in_four", "five_in_seven",
                   "travel_miles", "avg_leg_miles"]
            ],
            on=key,
            how="left",
        )
        .merge(
            phys[key + ["height_in", "weight_lb", "age", "experience"]],
            on=key,
            how="left",
        )
        .merge(
            prior,  # already person_id + season + prior_* cols
            on=key,
            how="left",
        )
    )

    # --- build feature list robustly ---
    schedule_cols = ["games", "b2b", "three_in_four", "five_in_seven",
                     "travel_miles", "avg_leg_miles"]
    physical_cols = ["height_in", "weight_lb", "age", "experience"]
    prior_cols_candidates = [
        "prior_injured_any_1y",
        "prior_injury_events_1y",
        "prior_injured_any_3y",
        "prior_injury_events_3y",
        "prior_injury_count_career",
    ]

    feature_cols = []

    for c in schedule_cols + physical_cols + prior_cols_candidates:
        if c in df.columns:
            feature_cols.append(c)
        else:
            # if the column is completely missing, create it as 0.0
            df[c] = 0.0
            feature_cols.append(c)

    # target
    if "y_injured_any" not in df.columns:
        raise RuntimeError("labels_player_season.parquet has no 'y_injured_any' column.")

    df = df.dropna(subset=["y_injured_any"]).copy()
    df["y_injured_any"] = df["y_injured_any"].astype(int)

    # fill any remaining NaNs in features
    df[feature_cols] = df[feature_cols].fillna(0.0)

    print("Feature columns used:", feature_cols)
    print("rows:", len(df))
    print("positive labels:", int(df["y_injured_any"].sum()))

    return df, feature_cols


def main():
    df, feature_cols = load_dataset()

    X = df[feature_cols].values
    y = df["y_injured_any"].values

    # scale continuous-ish features
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        Xs, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="saga",
        penalty="l2",
    )
    clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    auc = roc_auc_score(y_test, proba)
    print(f"\nAUC: {auc:.3f}\n")
    print(classification_report(y_test, preds, digits=3))

    coef = pd.Series(clf.coef_[0], index=feature_cols).sort_values(ascending=False)
    print("\nLogistic regression coefficients:")
    print(coef.to_string())


if __name__ == "__main__":
    main()
