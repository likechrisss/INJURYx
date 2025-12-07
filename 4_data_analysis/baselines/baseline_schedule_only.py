import os
import sys
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report

# make sure we can import injury_risk.utils
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))  # repo root from 4_data_analysis/baselines
SRC_PATH = os.path.join(ROOT, "2_data_preparation", "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from injury_risk.utils import path, PROCESSED  # noqa: E402


def load_dataset():
    labels = pd.read_parquet(path(PROCESSED, "labels_player_season.parquet"))
    feats = pd.read_parquet(path(PROCESSED, "features_schedule_team_level.parquet"))

    # --- rebuild y_injured_any if it's missing or all zeros ---
    if "y_injured_any" not in labels.columns or labels["y_injured_any"].sum() == 0:
        if "injury_events" in labels.columns:
            labels["y_injured_any"] = (labels["injury_events"] > 0).astype(int)
            print("[baseline] y_injured_any rebuilt from injury_events")
        else:
            raise RuntimeError(
                "No positive labels and no 'injury_events' column found in labels_player_season."
            )

    # merge on player + season
    key = ["person_id", "season"]
    df = labels.merge(
        feats[key + ["games", "b2b", "three_in_four", "five_in_seven",
                     "travel_miles", "avg_leg_miles"]],
        on=key,
        how="left",
        suffixes=("", "_feat"),
    )

    # features and target
    feature_cols = ["games", "b2b", "three_in_four",
                    "five_in_seven", "travel_miles", "avg_leg_miles"]

    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0.0

    df = df.dropna(subset=["y_injured_any"]).copy()
    df[feature_cols] = df[feature_cols].fillna(0.0)
    df["y_injured_any"] = df["y_injured_any"].astype(int)

    return df, feature_cols


def main():
    df, feature_cols = load_dataset()

    print("Dataset shape:", df.shape)
    print("Positive labels:", df["y_injured_any"].sum())

    X = df[feature_cols].values
    y = df["y_injured_any"].values

    # scale numeric features
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        Xs, y, test_size=0.2, random_state=42, stratify=y
    )

    # class_weight='balanced' because injuries are rare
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

    # feature importance (coefficients)
    coef = pd.Series(clf.coef_[0], index=feature_cols).sort_values(ascending=False)
    print("\nLogistic regression coefficients:")
    print(coef.to_string())


if __name__ == "__main__":
    main()