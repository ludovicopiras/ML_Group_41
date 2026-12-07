"""The final model (V19): an equal soft vote of three families on the official pipeline.

Members and settings come from the nested search of the last outer fold
(official_search_ludovico): logistic regression, extra trees and gradient boosting,
each with every cycle feature, each fitted on every training row.
Also here: V10 (the reference) and V17 (the same members blended in time order).
"""

import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.cleaning import TARGET
from src.features import FeatureSwitch
from src.preprocessing import SelectionSequence, recipe, skewed_columns
from src.validation import FOLD_STARTS, HORIZON

RANDOM_STATE = 42
CYCLE = dict(month_x_region=True, region=True, next_peak=True, seasonal=True)
THRESHOLD = 0.42        # final model: best F1 of the vote on the eight folds (compare_versions_ludovico)
V10_THRESHOLD = 0.42    # best F1 of V10 on the eight folds (notebook_submission_v10)
BLEND_THRESHOLD = 0.42  # V17: best F1 of the blend on folds 2-8 (official_ensembles_ludovico)
HELD_OUT_START = FOLD_STARTS[-1]  # V17: the last half-year, final learner rows


def official_skewed(train):
    """The log1p columns of the official pipeline: skewed columns of the cleaned training rows,
    before the cycle columns are added (as in official_search_ludovico)."""
    return skewed_columns(train.drop(columns=[TARGET, "random_noise"]))


def linear_pipeline(skewed, model, **switches):
    """Linear recipe + V10 selection (filter -> RFE -> L1) + model."""
    return Pipeline([("features", FeatureSwitch(**switches)), ("prep", recipe(skewed, linear=True)),
                     ("select", SelectionSequence()), ("model", model)])


def tree_pipeline(skewed, model, **switches):
    """Tree recipe (no log1p, no scaling), every column + model."""
    return Pipeline([("features", FeatureSwitch(**switches)), ("prep", recipe(skewed, linear=False)),
                     ("model", model)])


def final_members(skewed):
    return {
        "logistic": linear_pipeline(skewed, LogisticRegression(C=1.050619945159704, class_weight="balanced",
                                                               max_iter=2000), **CYCLE),
        "extra trees": tree_pipeline(skewed, ExtraTreesClassifier(n_estimators=500, max_depth=8, min_samples_leaf=20,
                                                                  max_features=0.3, n_jobs=1,
                                                                  random_state=RANDOM_STATE), **CYCLE),
        "GB": tree_pipeline(skewed, GradientBoostingClassifier(learning_rate=0.014413697528610409, n_estimators=305,
                                                               max_depth=2, min_samples_leaf=54, subsample=0.6,
                                                               random_state=RANDOM_STATE), **CYCLE),
    }


def final_model(skewed):
    """V19: equal soft vote of the three members, each fitted on every training row.

    Use with `official_skewed(train)`. V18 is the same vote with a skewed list computed after the
    cycle columns (log1p also on two seasonal columns of the logistic member).
    """
    return VotingClassifier(list(final_members(skewed).items()), voting="soft")


def v10_model(skewed):
    """V10 (notebook_submission_v10): month x region + linear recipe + V10 selection + L1 logistic, balanced.

    Same test labels as submissions/ML_Group_41_Version10.csv and same out-of-fold predictions.
    """
    return linear_pipeline(skewed, LogisticRegression(solver="saga", l1_ratio=1.0, class_weight="balanced",
                                                      max_iter=5000, random_state=RANDOM_STATE), month_x_region=True)


class TimeBlend(BaseEstimator, ClassifierMixin):
    """Blending in time order (V17).

    The members are fitted on rows dated before `held_out_start` minus the 90-day gap,
    the final learner on the members' probabilities for rows from `held_out_start` on.
    """

    def __init__(self, members, held_out_start=HELD_OUT_START, gap_days=HORIZON, threshold=BLEND_THRESHOLD):
        self.members = members
        self.held_out_start = held_out_start
        self.gap_days = gap_days
        self.threshold = threshold

    def _probabilities(self, X):
        return pd.DataFrame({name: m.predict_proba(X)[:, 1] for name, m in self.members_.items()}, index=X.index)

    def fit(self, X, y):
        dates = X["purchase_date"]
        start = pd.Timestamp(self.held_out_start)
        old = dates < start - pd.Timedelta(days=self.gap_days)
        held = dates >= start
        self.members_ = {name: clone(m).fit(X[old], y[old]) for name, m in self.members.items()}
        self.final_ = LogisticRegression(max_iter=1000).fit(self._probabilities(X[held]), y[held])
        self.classes_ = self.final_.classes_
        return self

    def predict_proba(self, X):
        return self.final_.predict_proba(self._probabilities(X))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def blend_model(skewed):
    """V17: the three members blended in time order."""
    return TimeBlend(final_members(skewed))
