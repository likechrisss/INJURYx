"""
threshold_optimization.py

Threshold optimization utilities for binary classifiers (e.g., NBA injury risk).

How to use in your baseline_xgboost_calibrated.py:

    from threshold_optimization import run_threshold_search

    # After you have y_test and platt_probs (or isotonic_probs):
    df_thresh = run_threshold_search(
        y_true=y_test,
        y_proba=platt_probs,        # or isotonic
        fn_weight=3.0,              # cost weight for false negatives
        fp_weight=1.0,              # cost weight for false positives
        label_pos=1,
        verbose=True
    )

    # df_thresh is a pandas DataFrame with one row per threshold.
"""

import numpy as np
import pandas as pd
from typing import Iterable, Optional, Tuple, Dict
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def _compute_confusion_components(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_pos: int = 1
) -> Tuple[int, int, int, int]:
    """
    Return (TN, FP, FN, TP) for a binary classification problem.
    """
    # confusion_matrix order: [[TN, FP], [FN, TP]] if labels=[0,1]
    labels = [0, 1] if label_pos == 1 else [1, 0]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    tn, fp, fn, tp = cm.ravel()
    return tn, fp, fn, tp


def evaluate_thresholds(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: Optional[Iterable[float]] = None,
    fn_weight: float = 3.0,
    fp_weight: float = 1.0,
    label_pos: int = 1,
) -> pd.DataFrame:
    """
    Sweep thresholds and compute metrics.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
        True binary labels (0/1).
    y_proba : array-like of shape (n_samples,)
        Predicted probabilities for the positive class.
    thresholds : iterable of float, optional
        Thresholds to evaluate. If None, uses np.linspace(0.05, 0.95, 19).
    fn_weight : float
        Cost weight for false negatives (missing an injury).
    fp_weight : float
        Cost weight for false positives (false alarm).
    label_pos : int
        Value of the positive class (usually 1).

    Returns
    -------
    df : pd.DataFrame
        One row per threshold, with metrics:
        - threshold
        - accuracy
        - precision
        - recall
        - f1
        - specificity
        - balanced_accuracy
        - tn, fp, fn, tp
        - cost
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)

    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)

    rows = []

    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)

        tn, fp, fn, tp = _compute_confusion_components(y_true, y_pred, label_pos=label_pos)

        # Avoid division warnings: use zero_division=0
        precision = precision_score(y_true, y_pred, pos_label=label_pos, zero_division=0)
        recall = recall_score(y_true, y_pred, pos_label=label_pos, zero_division=0)
        f1 = f1_score(y_true, y_pred, pos_label=label_pos, zero_division=0)
        accuracy = accuracy_score(y_true, y_pred)

        # Specificity = TN / (TN + FP)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        # Balanced accuracy
        balanced_accuracy = (recall + specificity) / 2.0

        # Custom cost: penalize FN and FP differently
        cost = fn_weight * fn + fp_weight * fp

        rows.append(
            {
                "threshold": thr,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "specificity": specificity,
                "balanced_accuracy": balanced_accuracy,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "cost": cost,
            }
        )

    df = pd.DataFrame(rows)
    return df


def summarize_best_thresholds(
    df: pd.DataFrame,
    sort_metrics: Optional[Iterable[str]] = None,
) -> Dict[str, Dict]:
    """
    From the threshold DataFrame, pick the best thresholds for given metrics.

    Parameters
    ----------
    df : pd.DataFrame
        Output from evaluate_thresholds.
    sort_metrics : iterable of str, optional
        Metrics to summarize. Default: ['f1', 'recall', 'balanced_accuracy', 'cost'].

    Returns
    -------
    summary : dict
        For each metric, the row (as dict) of the best threshold.
    """
    if sort_metrics is None:
        sort_metrics = ["f1", "recall", "balanced_accuracy", "cost"]

    summary = {}
    for metric in sort_metrics:
        if metric not in df.columns:
            continue

        if metric == "cost":
            # For cost: lower is better
            best_row = df.sort_values(metric, ascending=True).iloc[0]
        else:
            # For other metrics: higher is better
            best_row = df.sort_values(metric, ascending=False).iloc[0]

        summary[metric] = best_row.to_dict()

    return summary


def run_threshold_search(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    fn_weight: float = 3.0,
    fp_weight: float = 1.0,
    label_pos: int = 1,
    thresholds: Optional[Iterable[float]] = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Convenience function: evaluate thresholds + print best ones.

    Returns the full metrics DataFrame.
    """
    df = evaluate_thresholds(
        y_true=y_true,
        y_proba=y_proba,
        thresholds=thresholds,
        fn_weight=fn_weight,
        fp_weight=fp_weight,
        label_pos=label_pos,
    )

    summary = summarize_best_thresholds(df)

    if verbose:
        print("\n=== Threshold optimization summary ===")
        for metric, row in summary.items():
            thr = row["threshold"]
            print(f"\nBest by {metric}: threshold = {thr:.3f}")
            print(
                f"  accuracy={row['accuracy']:.3f}, "
                f"precision={row['precision']:.3f}, "
                f"recall={row['recall']:.3f}, "
                f"f1={row['f1']:.3f}, "
                f"specificity={row['specificity']:.3f}, "
                f"balanced_accuracy={row['balanced_accuracy']:.3f}, "
                f"cost={row['cost']:.1f}, "
                f"tp={row['tp']}, fp={row['fp']}, fn={row['fn']}, tn={row['tn']}"
            )

    return df


if __name__ == "__main__":
    # Example standalone usage (toy demo).
    # Replace this with your actual y_true, y_proba arrays or remove the block.
    rng = np.random.RandomState(42)
    y_true_demo = rng.binomial(1, 0.6, size=1000)
    y_proba_demo = y_true_demo * 0.6 + rng.uniform(0, 0.4, size=1000)  # fake correlated probs

    df_demo = run_threshold_search(
        y_true=y_true_demo,
        y_proba=y_proba_demo,
        fn_weight=3.0,
        fp_weight=1.0,
        label_pos=1,
        verbose=True,
    )


    # If you want to inspect:
    # print(df_demo.head())
