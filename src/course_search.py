"""PreparedEstimator and CachedSearchCV from the course's preprocessing.py (week 13 practical).

Copied unchanged from ML_DSAA_Practicals/solutions/week_13/preprocessing.py, from
`_fit_preprocessor` to the end of the file. Only the imports below are added so the
block runs on its own.
"""

import numpy as np
from sklearn.base import BaseEstimator, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils import get_tags
from sklearn.utils.metaestimators import available_if
from sklearn.utils.parallel import Parallel, delayed
from tqdm.auto import tqdm


def _fit_preprocessor(preprocessor, X, y):
    """Fit one cloned preprocessor; cache keys include the rows, labels and recipe."""
    fitted = clone(preprocessor)
    return fitted, fitted.fit_transform(X, y)


def _transform_preprocessor(preprocessor, X):
    """Transform rows with one fitted recipe; its fitted state is part of the cache key."""
    return preprocessor.transform(X)


class PreparedEstimator(BaseEstimator):
    """Fit preprocessing and a model, optionally calibrating their complete fit.

    Calibration splits raw rows before fitting either part. A search may supply
    a Memory cache to reuse preprocessing only for identical training inputs.
    """

    def __init__(self, preprocessor, estimator, *, calibration=None, memory=None):
        """Store the unfitted parts, optional calibration method and fit cache."""
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.calibration = calibration
        self.memory = memory

    def __sklearn_tags__(self):
        """The estimator's type and target tags."""
        tags = super().__sklearn_tags__()
        wrapped = get_tags(self.estimator)
        tags.estimator_type = wrapped.estimator_type
        tags.target_tags = wrapped.target_tags
        tags.classifier_tags = wrapped.classifier_tags
        tags.regressor_tags = wrapped.regressor_tags
        return tags

    def fit(self, X, y):
        """Fit on raw rows, keeping calibration validation rows out of preprocessing."""
        if self.calibration is not None:
            base = clone(self).set_params(calibration=None)
            self.estimator_ = CalibratedClassifierCV(
                base, method=self.calibration).fit(X, y)
        else:
            fit_preprocessor = (_fit_preprocessor if self.memory is None
                                else self.memory.cache(_fit_preprocessor))
            self.preprocessor_, ready = fit_preprocessor(self.preprocessor, X, y)
            self.estimator_ = clone(self.estimator).fit(ready, y)
        if hasattr(self.estimator_, "classes_"):
            self.classes_ = self.estimator_.classes_
        return self

    def _model_input(self, X):
        """Pass raw rows to calibration and prepared rows to an ordinary model."""
        if self.calibration is not None:
            return X
        transform = (_transform_preprocessor if self.memory is None
                     else self.memory.cache(_transform_preprocessor))
        return transform(self.preprocessor_, X)

    def predict(self, X):
        """Predict through the fitted preprocessing and model."""
        return self.estimator_.predict(self._model_input(X))

    @available_if(lambda self: self.calibration is not None
                  or hasattr(self.estimator, "predict_proba"))
    def predict_proba(self, X):
        """Class probabilities through the complete fitted estimator."""
        return self.estimator_.predict_proba(self._model_input(X))

    @available_if(lambda self: self.calibration is None
                  and hasattr(self.estimator, "decision_function"))
    def decision_function(self, X):
        """Decision scores when the uncalibrated estimator supports them."""
        return self.estimator_.decision_function(self._model_input(X))


def _prepare_fold(preprocessor, X, y, fit_at, score_at):
    """Fit a copy of `preprocessor` on one fold's fit rows and transform both sides."""
    X_fit, y_fit = X.iloc[fit_at], y.iloc[fit_at]
    fitted = clone(preprocessor).fit(X_fit, y_fit)
    return {"X_fit": fitted.transform(X_fit), "y_fit": y_fit,
            "X_score": fitted.transform(X.iloc[score_at]), "y_score": y.iloc[score_at]}


def prepared_folds(preprocessor, folds, X, y, *, n_jobs=None):
    """One dict per fold: 'X_fit', 'y_fit', 'X_score' and 'y_score'.

    `folds` is a splitter or a list of (fit, score) positions; a copy of
    `preprocessor` is fitted on each fold's fit rows alone.
    """
    splits = folds.split(X, y) if hasattr(folds, "split") else folds
    completed = Parallel(n_jobs=n_jobs, return_as="generator")(
        delayed(_prepare_fold)(preprocessor, X, y, fit_at, score_at)
        for fit_at, score_at in splits)
    return list(tqdm(completed, total=folds.get_n_splits(X, y) if hasattr(folds, "get_n_splits") else None,
                     desc="Prepare training folds", unit="fold", leave=False))


# -------------------------------------------------------------------------
# A search that never prepares the same rows twice, and a uniform draw
# -------------------------------------------------------------------------

import contextlib
import copy
import os
import uuid
from tempfile import TemporaryDirectory

import joblib
from joblib import Memory
from sklearn.base import BaseEstimator, clone, is_classifier
from sklearn.model_selection import (
    GridSearchCV, ParameterGrid, ParameterSampler, RandomizedSearchCV, check_cv)
from sklearn.utils import check_random_state, get_tags, indexable
from sklearn.utils.metaestimators import available_if
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import check_is_fitted

try:
    from filelock import FileLock
except ImportError:  # without it a search may repeat a fit two workers start together, never change a number
    FileLock = None


class LockedMemory(Memory):
    """A joblib `Memory` that computes each cache entry once, even when workers ask together.

    `cache(func)` stores one file per distinct call, named by a hash of the
    function's bytecode, its name and its arguments (those listed in `ignore`
    left out). A worker that finds the file reads it. A worker that does not
    takes a lock named by the same hash, looks again, and only then computes
    and stores the result, so two workers never compute the same entry. Unlike
    `Memory.cache`, it never reads the function's source file, so a worker that
    cannot open that file does not invalidate the cache.
    """

    def cache(self, func=None, ignore=None, *args, **kwargs):
        """Cache `func` in `location`, guarding each entry with a lock."""
        if func is None or self.location is None:
            return super().cache(func, ignore, *args, **kwargs)
        folder = os.path.join(self.location, "locked")
        os.makedirs(folder, exist_ok=True)
        code = func.__code__
        identity = (func.__module__, func.__qualname__, code.co_code, repr(code.co_consts), code.co_names)
        left_out = set(ignore or ())

        def cached(*call_args, **call_kwargs):
            kept = {name: value for name, value in call_kwargs.items() if name not in left_out}
            key = joblib.hash((identity, call_args, kept))
            path = os.path.join(folder, key + ".pkl")
            if os.path.exists(path):
                return joblib.load(path)
            with (FileLock(os.path.join(folder, key + ".lock")) if FileLock is not None else contextlib.nullcontext()):
                if os.path.exists(path):
                    return joblib.load(path)
                result = func(*call_args, **call_kwargs)
                partial = path + "." + uuid.uuid4().hex + ".tmp"
                joblib.dump(result, partial)
                os.replace(partial, path)
                return result

        return cached


def _search_rows(values, positions):
    """The rows at `positions` of a pandas object or an array."""
    return values.iloc[positions] if hasattr(values, "iloc") else values[positions]


def _same_folds_every_call(cv):
    """True when `cv.split` returns the same folds each time it is called."""
    seed = getattr(cv, "random_state", 0)
    if isinstance(seed, np.random.RandomState):
        return False
    return seed is not None or getattr(cv, "shuffle", True) is False


def _prepare_rows(memory, preprocessor, X_fit, y_fit, X_score, X_extra):
    """Fill the cache for one setting and one split: the fit, then the transform of each row set."""
    fit = memory.cache(_fit_preprocessor)
    fit(preprocessor, X_fit, y_fit)
    fitted, _ = fit(preprocessor, X_fit, y_fit)  # the stored copy, which is what a later transform is keyed by
    transform = memory.cache(_transform_preprocessor)
    for rows in (X_score, X_extra):
        if rows is not None:
            transform(fitted, rows)


def _search_has(name):
    """`available_if` check: the wrapped search, fitted or not, offers `name`."""
    def check(self):
        return hasattr(self.search_ if hasattr(self, "search_") else self.search, name)
    return check


class CachedSearchCV(BaseEstimator):
    """Run any scikit-learn search so that no preprocessing is repeated.

    `search` is a search object such as `GridSearchCV`, `RandomizedSearchCV` or a
    halving search, whose estimator is a `PreparedEstimator`. During `fit` the
    estimator receives a temporary disk cache keyed by the preprocessor settings and the
    rows, the search runs, and the cache is removed. After the fit the wrapper
    holds the search's results and answers `predict`, `predict_proba`, `score` and
    the other methods the best estimator has.

    A grid, or a random search with an integer `random_state`, lists its
    candidates before it runs, so every distinct setting is fitted once per
    fold first, in parallel, and every fit inside the search is a cache hit. A
    search that picks candidates as it goes fills the cache while it runs, and a
    lock makes two workers wait for one fit instead of repeating it. A search whose
    estimator has no free `memory` parameter runs exactly as it would unwrapped.
    """

    def __init__(self, search):
        """Store the search to run."""
        self.search = search

    def __sklearn_tags__(self):
        """The wrapped search's tags."""
        return copy.deepcopy(get_tags(self.search))

    def __sklearn_is_fitted__(self):
        """Fitted once the search has run."""
        return hasattr(self, "search_")

    def _candidates(self, search):
        """The candidates a search will score, or None when it chooses them as it goes."""
        if isinstance(search, GridSearchCV):
            return list(ParameterGrid(search.param_grid))
        if isinstance(search, RandomizedSearchCV) and isinstance(search.random_state, (int, np.integer)):
            return list(ParameterSampler(search.param_distributions, search.n_iter, random_state=search.random_state))
        return None

    def _prewarm(self, search, memory, X, y, groups):
        """Fit every distinct (preprocessor setting, fit rows) pair once, before the search runs."""
        candidates = self._candidates(search)
        base = search.estimator
        cv = check_cv(search.cv, y, classifier=is_classifier(base))
        if candidates is None or not isinstance(base, PreparedEstimator) or not _same_folds_every_call(cv):
            return
        X, y, groups = indexable(X, y, groups)
        settings = {}
        for candidate in candidates:
            model = clone(base).set_params(**candidate)
            if getattr(model, "calibration", None) is None:
                settings.setdefault(joblib.hash(model.preprocessor), model.preprocessor)
        splits = list(cv.split(X, y, groups))
        extra = bool(getattr(search, "return_train_score", False))
        Parallel(n_jobs=search.n_jobs)(
            delayed(_prepare_rows)(memory, preprocessor, _search_rows(X, fit_at), _search_rows(y, fit_at),
                                   _search_rows(X, score_at), _search_rows(X, fit_at) if extra else None)
            for preprocessor in settings.values() for fit_at, score_at in splits)

    def fit(self, X, y=None, **params):
        """Run the search with a temporary preparation cache and keep its results."""
        search = clone(self.search)
        estimator = getattr(search, "estimator", None)
        cached = (estimator is not None and hasattr(estimator, "get_params")
                  and "memory" in estimator.get_params(deep=False) and estimator.get_params(deep=False)["memory"] is None)
        with TemporaryDirectory(prefix="prepared-search-") as location:
            if cached:
                memory = LockedMemory(location, verbose=0)
                search.set_params(estimator__memory=memory)
                self._prewarm(search, memory, X, y, params.get("groups"))
            search.fit(X, y, **params)
            if cached:
                # The folder is removed on leaving: no fitted model may keep a handle on it.
                search.set_params(estimator__memory=None)
                if hasattr(search, "best_estimator_"):
                    search.best_estimator_.set_params(memory=None)
        self.search_ = search
        for name, value in vars(search).items():
            if name.endswith("_") and not name.startswith("_") and not isinstance(getattr(type(self), name, None), property):
                setattr(self, name, value)
        return self

    def _fitted_search(self):
        """The fitted search; calling before `fit` raises a `NotFittedError`."""
        check_is_fitted(self, "search_")
        return self.search_

    @property
    def classes_(self):
        """The class labels of the best estimator."""
        return self._fitted_search().classes_

    @property
    def n_features_in_(self):
        """The number of columns seen by the best estimator."""
        return self._fitted_search().n_features_in_

    @property
    def feature_names_in_(self):
        """The column names seen by the best estimator."""
        return self._fitted_search().feature_names_in_

    @available_if(_search_has("predict"))
    def predict(self, X):
        """Predict with the best estimator."""
        return self._fitted_search().predict(X)

    @available_if(_search_has("predict_proba"))
    def predict_proba(self, X):
        """Class probabilities from the best estimator."""
        return self._fitted_search().predict_proba(X)

    @available_if(_search_has("predict_log_proba"))
    def predict_log_proba(self, X):
        """Log class probabilities from the best estimator."""
        return self._fitted_search().predict_log_proba(X)

    @available_if(_search_has("decision_function"))
    def decision_function(self, X):
        """Decision scores from the best estimator."""
        return self._fitted_search().decision_function(X)

    @available_if(_search_has("transform"))
    def transform(self, X):
        """Transform rows with the best estimator."""
        return self._fitted_search().transform(X)

    @available_if(_search_has("inverse_transform"))
    def inverse_transform(self, X):
        """Invert the best estimator's transform."""
        return self._fitted_search().inverse_transform(X)

    @available_if(_search_has("score_samples"))
    def score_samples(self, X):
        """Per-row scores from the best estimator."""
        return self._fitted_search().score_samples(X)

    def score(self, X, y=None, **params):
        """Score with the search's scorer, as the search does."""
        return self._fitted_search().score(X, y, **params)
