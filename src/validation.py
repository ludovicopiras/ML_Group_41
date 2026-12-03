"""The group's assessment protocol, as defined in notebook_submission_v10.ipynb (Section 3).

Eight expanding time folds with half-year validation blocks (2021-01 -> 2025-02); each fold trains
only on purchases made more than 90 days before its block starts. Candidates are compared on ROC AUC
with `paired_delta` (two-SEM rule); F1 is measured as rolling F1, with the threshold always chosen
on earlier folds.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HORIZON = 90  # days the target looks ahead
FOLD_STARTS = pd.date_range("2021-01-01", "2024-07-01", freq="6MS")
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.01), 2)


def time_splits(dates, starts, gap_days=HORIZON):
    """Fold k validates on [starts[k], starts[k+1]) and trains on rows before starts[k] - gap_days (positions)."""
    dates = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
    bounds = list(pd.to_datetime(starts)) + [dates.max() + pd.Timedelta(days=1)]
    return [(np.flatnonzero(dates < s - pd.Timedelta(days=gap_days)), np.flatnonzero((dates >= s) & (dates < e)))
            for s, e in zip(bounds[:-1], bounds[1:])]


def make_folds(dates):
    """The eight folds of the protocol."""
    return time_splits(dates, FOLD_STARTS)


def sem(d):
    return np.std(d, ddof=1) / np.sqrt(len(d))


def paired_delta(scores, reference):
    """Mean fold-by-fold difference from `reference`, its SEM, wins and the verdict at two SEM (week 4)."""
    d = np.asarray(scores) - np.asarray(reference)
    s = sem(d) if d.any() else 0.0
    verdict = ("identical on every split" if not d.any() else "inside the noise" if abs(d.mean()) <= 2 * s
               else "better" if d.mean() > 0 else "worse")
    return {"dAUC": d.mean(), "SEM": s, "wins": f"{int((d > 0).sum())}/{len(d)}", "verdict": verdict}


def best_threshold(y_true, proba):
    """Threshold with the highest F1 (the first one on ties); F1 = 2TP / (2TP + FP + FN) for all thresholds at once."""
    y_true = np.asarray(y_true).astype(bool)
    pred = np.asarray(proba)[:, None] >= THRESHOLDS
    tp = (pred & y_true[:, None]).sum(axis=0)
    fp = (pred & ~y_true[:, None]).sum(axis=0)
    fn = y_true.sum() - tp
    den = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, den, out=np.zeros(len(THRESHOLDS)), where=den > 0)
    return THRESHOLDS[int(np.argmax(f1))]


def rolling_f1(labels, probas):
    """F1 of folds 2..k, each at the threshold with the highest F1 on all the earlier folds.

    `labels` and `probas` are lists with one array per fold, in time order.
    """
    return np.array([f1_score(labels[k], probas[k] >= best_threshold(np.concatenate(labels[:k]),
                                                                     np.concatenate(probas[:k])))
                     for k in range(1, len(labels))])
