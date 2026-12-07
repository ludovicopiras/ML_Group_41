"""Feature engineering: the cycle features (features_cycle_ludovico).

`add_cycle_columns` adds every candidate column to train and test once (month x region,
region, days to the next RG17 peak, seasonal history); `FeatureSwitch` keeps the ones a
model asks for, so a search can switch them on and off.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.paths import DATA_RAW

ALWAYS_DROP = ["customer_id", "purchase_date", "random_noise"]
MIN_REGION_ROWS = 150  # regions with fewer training rows are grouped as "other"
SEASONAL_COLUMNS = ["season_last_year", "season_share_years", "season_mean_count"]


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def days_to_next_peak(dates):
    """Days from each date to the first day of the next peak month (March, July, November)."""
    month, year = dates.dt.month.to_numpy(), dates.dt.year.to_numpy()
    next_month = np.select([month < 3, month < 7, month < 11], [3, 7, 11], 3)
    next_year = np.where(month >= 11, year + 1, year)
    start = pd.to_datetime(pd.DataFrame({"year": next_year, "month": next_month, "day": 1})).to_numpy()
    return (start - dates.to_numpy()) / np.timedelta64(1, "D")


def seasonal_history(rows, missing):
    """Purchases of the customer in the 90 days after the same date 1, 2 and 3 years earlier.

    `rows` holds `customer_id` and `purchase_date` of train and test (dates only, no target).
    `missing` is the (start, end) of the period with no rows: a window that overlaps it,
    or starts before the customer's first purchase, is unknown (NaN).
    """
    dates_of = rows.groupby("customer_id")["purchase_date"].apply(lambda s: np.sort(s.to_numpy()))
    first_of = rows.groupby("customer_id")["purchase_date"].min()

    def same_window(years):
        starts = rows["purchase_date"] - pd.Timedelta(days=365 * years)
        counts = []
        for customer, start in zip(rows["customer_id"], starts):
            end = start + pd.Timedelta(days=90)
            if start < first_of[customer] or (start < missing[1] and end > missing[0]):
                counts.append(np.nan)
                continue
            dates = dates_of[customer]
            counts.append(np.searchsorted(dates, np.datetime64(end), "right")
                          - np.searchsorted(dates, np.datetime64(start), "right"))
        return pd.Series(counts, index=rows.index, dtype=float)

    windows = pd.concat({k: same_window(k) for k in [1, 2, 3]}, axis=1)
    return pd.DataFrame({
        "season_last_year": windows[1],
        "season_share_years": (windows > 0).astype(float).where(windows.notna()).mean(axis=1),
        "season_mean_count": windows.mean(axis=1),
    })


def cycle_columns(frame, region, main_regions, seasonal):
    """`frame` plus every candidate column: month, month x region, region, next peak, seasonal."""
    is_rg17 = frame["customer_id"].map(region).eq("RG17").to_numpy()
    month = frame["purchase_date"].dt.month.astype(str)
    return frame.assign(
        purchase_month=month,
        month_x_region=month + "_" + np.where(is_rg17, "RG17", "other"),
        region=frame["customer_id"].map(region).where(lambda s: s.isin(main_regions), "other").astype(str),
        next_peak_rg17=np.where(is_rg17, days_to_next_peak(frame["purchase_date"]), 0.0),
    ).join(seasonal)


def add_cycle_columns(X, test):
    """Train features `X` and `test` with every candidate column; region from clientes.csv."""
    clientes = pd.read_csv(DATA_RAW / "clientes.csv").set_index("customer_id")
    region = clientes["commercial_region"].str.extract(r"(RG\d+)")[0].fillna("missing")
    main_regions = region[X["customer_id"]].value_counts().loc[lambda s: s >= MIN_REGION_ROWS].index.tolist()
    seasonal = seasonal_history(pd.concat([X, test])[["customer_id", "purchase_date"]],
                                (X["purchase_date"].max(), test["purchase_date"].min()))
    return cycle_columns(X, region, main_regions, seasonal), cycle_columns(test, region, main_regions, seasonal)


class FeatureSwitch(BaseEstimator, TransformerMixin):
    """Keep the cycle columns a configuration asks for, then drop the identifiers.

    `month_x_region` replaces the month with month x region (RG17 / other); `month=False` drops the calendar.
    """

    def __init__(self, month_x_region=False, region=False, next_peak=False, seasonal=False, month=True):
        self.month_x_region = month_x_region
        self.region = region
        self.next_peak = next_peak
        self.seasonal = seasonal
        self.month = month

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if self.month_x_region:
            X = X.assign(purchase_month=X["month_x_region"])
        drop = ALWAYS_DROP + ["month_x_region"]
        drop += [] if self.month or self.month_x_region else ["purchase_month"]
        drop += [] if self.region else ["region"]
        drop += [] if self.next_peak else ["next_peak_rg17"]
        drop += [] if self.seasonal else SEASONAL_COLUMNS
        return X.drop(columns=[c for c in drop if c in X.columns])
