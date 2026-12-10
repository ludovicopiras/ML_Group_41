"""Helpers for the open-ended section: drift between train and test.

Used by section IV of notebooks/ML_Group_41_final.ipynb (standalone version:
notebooks/experiments/open_ended_drift_ludovico.ipynb).

Nothing here changes the official pipeline: the final model is still `src.models.final_model`.
Adversarial validation (a classifier two-sample test) and permutation importance.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.features import ALWAYS_DROP, SEASONAL_COLUMNS
from src.paths import PROJECT_ROOT
from src.preprocessing import recipe

RANDOM_STATE = 42
FIGURES = PROJECT_ROOT / "figures" / "open_ended"
# Columns that say *when* a row is, not *who* the customer is: the ones built from the purchase date,
# and document_series, which is "Series 2" on every purchase from 2022 on (Series 1 and 3 end in 2021).
TIME_MARKERS = ["purchase_month", "month_x_region", "next_peak_rg17", *SEASONAL_COLUMNS, "document_series"]


def adversarial_columns(X, time_markers=True):
    """Inputs of the adversarial classifier: identifiers and the raw date always out."""
    drop = ALWAYS_DROP + ([] if time_markers else TIME_MARKERS)
    return [c for c in X.columns if c not in drop]


def adversarial_pipeline(random_state=RANDOM_STATE):
    """Tree recipe (mode / one-hot, median) + a small HistGradientBoosting."""
    return Pipeline([("prep", recipe((), linear=False)),
                     ("model", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                                              random_state=random_state))])


def adversarial_validation(A, B, n_splits=5, n_repeats=0, random_state=RANDOM_STATE):
    """Label the rows of `B` 1 and those of `A` 0, stratified k-fold.

    Returns the ROC AUC of every fold and, if `n_repeats` > 0, the permutation importance of every
    column (drop of ROC AUC on the held-out fold when the column is shuffled, mean over folds and repeats).
    """
    Z = pd.concat([A, B], ignore_index=True)
    label = np.r_[np.zeros(len(A)), np.ones(len(B))]
    rng = np.random.default_rng(random_state)
    aucs, drops = [], []
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=random_state).split(Z, label):
        model = clone(adversarial_pipeline(random_state)).fit(Z.iloc[tr], label[tr])
        aucs.append(roc_auc_score(label[va], model.predict_proba(Z.iloc[va])[:, 1]))
        if n_repeats:
            drops.append(permutation_drop(model, Z.iloc[va], label[va], Z.columns, n_repeats, rng))
    importance = pd.concat(drops, axis=1).mean(axis=1).sort_values(ascending=False) if drops else None
    return np.array(aucs), importance


def permutation_drop(model, X, y, columns, n_repeats, rng):
    """Mean drop of ROC AUC when each column of `columns` is shuffled (rows keep their other values)."""
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for col in columns:
        scores = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            scores.append(roc_auc_score(y, model.predict_proba(shuffled)[:, 1]))
        out[col] = base - np.mean(scores)
    return pd.Series(out)
