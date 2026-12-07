"""Helpers for the open-ended section: drift between train and test (open_ended_drift.ipynb).

Nothing here changes the official pipeline: the final model is still `src.models.final_model`.
- adversarial validation (classifier two-sample test) and its permutation importance;
- KS statistic and population stability index (PSI) for one column;
- `TimeRelative`: the cumulative columns replaced by rates (remedy B);
- importance weights from an adversarial model and a weighted soft vote (remedy C).
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.base import BaseEstimator, TransformerMixin, clone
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
# Columns that can only grow with the customer's age: the suspects of the drift.
CUMULATIVE = ["customer_tenure_days", "prior_purchase_count", "prior_total_spend"]


# ---------------------------------------------------------------- adversarial validation

def adversarial_columns(X, time_markers=True):
    """Model inputs of the adversarial classifier: identifiers and the raw date always out."""
    drop = ALWAYS_DROP + ([] if time_markers else TIME_MARKERS)
    return [c for c in X.columns if c not in drop]


def adversarial_pipeline(random_state=RANDOM_STATE):
    """Tree recipe (mode / one-hot, median) + a small HistGradientBoosting."""
    return Pipeline([("prep", recipe((), linear=False)),
                     ("model", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15,
                                                              random_state=random_state))])


def adversarial_validation(A, B, n_splits=5, n_repeats=0, random_state=RANDOM_STATE):
    """Label the rows of `B` 1 and those of `A` 0, stratified k-fold.

    Returns the ROC AUC of every fold, the out-of-fold probability of being in `B` (A rows first)
    and, if `n_repeats` > 0, the permutation importance of every column (drop of ROC AUC on the
    held-out fold when the column is shuffled, mean over folds and repeats).
    """
    Z = pd.concat([A, B], ignore_index=True)
    label = np.r_[np.zeros(len(A)), np.ones(len(B))]
    rng = np.random.default_rng(random_state)
    aucs, oof, drops = [], np.empty(len(Z)), []
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=random_state).split(Z, label):
        model = adversarial_pipeline(random_state).fit(Z.iloc[tr], label[tr])
        oof[va] = model.predict_proba(Z.iloc[va])[:, 1]
        aucs.append(roc_auc_score(label[va], oof[va]))
        if n_repeats:
            drops.append(permutation_drop(model, Z.iloc[va], label[va], Z.columns, n_repeats, rng))
    importance = pd.concat(drops, axis=1).mean(axis=1).sort_values(ascending=False) if drops else None
    return np.array(aucs), oof, importance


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


# ---------------------------------------------------------------- one column, two samples

def psi(expected, actual, bins=10, eps=1e-4):
    """Population stability index of `actual` against `expected`, on the deciles of `expected`.

    Usual reading: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift.
    """
    e, a = pd.Series(expected).dropna().to_numpy(), pd.Series(actual).dropna().to_numpy()
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.clip(np.histogram(e, edges)[0] / len(e), eps, None)
    pa = np.clip(np.histogram(a, edges)[0] / len(a), eps, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def shift_table(A, B, columns):
    """Median of A and B, KS statistic (with p-value) and PSI of every numeric column in `columns`."""
    rows = {}
    for c in columns:
        ks = ks_2samp(A[c].dropna(), B[c].dropna())
        rows[c] = {"median A": A[c].median(), "median B": B[c].median(), "KS": ks.statistic, "KS p-value": ks.pvalue,
                   "PSI": psi(A[c], B[c])}
    return pd.DataFrame(rows).T


def level_table(A, B, columns):
    """Categorical columns: number of levels in A and B, share of B rows in a level never seen in A."""
    return pd.DataFrame({c: {"levels A": A[c].nunique(), "levels B": B[c].nunique(),
                             "B rows in a level unseen in A": (~B[c].dropna().isin(set(A[c].dropna()))).mean()}
                         for c in columns}).T


# ---------------------------------------------------------------- remedy B: time-relative columns

class TimeRelative(BaseEstimator, TransformerMixin):
    """Replace the cumulative columns with rates that do not grow with the customer's age.

    - purchases per year and spend per year of tenure (tenure floored at `min_days`, so a first-time
      customer does not get an infinite rate);
    - share of the past purchases made in the last 365 days (0 for a first-time customer).
    The windowed columns (purchase_count_30d ... spend_365d) are already relative to the purchase date and stay.
    Stateless.
    """

    def __init__(self, min_days=30):
        self.min_days = min_days

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        years = X["customer_tenure_days"].clip(lower=self.min_days) / 365.25
        past = X["prior_purchase_count"]
        return X.assign(
            purchases_per_year=past / years,
            spend_per_year=X["prior_total_spend"] / years,
            share_last_year=(X["purchase_count_365d"] / past.where(past > 0)).clip(upper=1).fillna(0.0),
        ).drop(columns=CUMULATIVE)


def time_relative(pipeline):
    """`pipeline` with `TimeRelative` as its first step."""
    return Pipeline([("relative", TimeRelative()), *pipeline.steps])


# ---------------------------------------------------------------- remedy C: importance weighting

def importance_weights(A, B, clip=(0.1, 10.0), n_splits=5, random_state=RANDOM_STATE):
    """Weights for the rows of `A` so that `A` looks like `B`: w = p / (1 - p) * |A| / |B|.

    p is the out-of-fold probability (adversarial model, A vs B) that a row of A belongs to B;
    the weights are clipped and rescaled to mean 1. Uses only the features of B, never a target.
    """
    _, oof, _ = adversarial_validation(A, B, n_splits=n_splits, random_state=random_state)
    p = np.clip(oof[:len(A)], 1e-6, 1 - 1e-6)
    w = np.clip(p / (1 - p) * len(A) / len(B), *clip)
    return w / w.mean()


def weighted_vote_proba(members, X_fit, y_fit, weights, X_pred):
    """Soft vote of `members` (pipelines ending in a step named 'model'), each fitted with sample weights."""
    probas = [clone(m).fit(X_fit, y_fit, model__sample_weight=weights).predict_proba(X_pred)[:, 1]
              for m in members.values()]
    return np.mean(probas, axis=0)
