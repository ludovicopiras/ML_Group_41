"""Cleaning rules: fixed, identical for train and test, learned from nothing.

From `notebook_submission_v10` (Section 2). They give exactly the same frames as
`cleaning_ludovico`: same rows, same columns, same value in every cell.
"""

import numpy as np
import pandas as pd

from src.paths import DATA_RAW

TARGET = "repeat_purchase_90d"
COLUMN_MAP = {"Total a Pagar": "total_to_pay", "Total Bruto": "total_gross", "Total Liquido": "total_net",
              "Total Imp_": "total_tax", "Total Portes": "total_shipping", "Total Desc_ Global": "discount_global",
              "Total Desc_ Linha": "discount_line", "Custo": "cost", "N_ Detalhes": "n_lines"}
CATEGORICAL = ["payment_type", "salesperson", "commercial_zone", "transport_method", "warehouse", "document_series"]
WINDOWS = [30, 90, 180, 365]
DAY_COLS = ["days_since_previous_purchase", "customer_tenure_days", "prior_mean_gap_days", "prior_std_gap_days"]
COUNT_COLS = ["n_lines", "invoice_count_current_purchase", "prior_purchase_count"] + [f"purchase_count_{w}d" for w in WINDOWS]
AMOUNT_COLS = (["total_to_pay", "total_gross", "total_net", "total_tax", "total_shipping", "discount_global",
                "discount_line", "cost", "prior_total_spend", "prior_mean_purchase_value", "prior_std_purchase_value",
                "prior_min_purchase_value", "prior_max_purchase_value"] + [f"spend_{w}d" for w in WINDOWS])
PLACEHOLDER = 1e9  # stands in for a real amount in the raw data
TOL = 0.01         # float tolerance


def rename_and_type(df):
    df = df.rename(columns=COLUMN_MAP)
    df["purchase_date"] = pd.to_datetime(df["purchase_date"])
    for col in CATEGORICAL:
        df[col] = df[col].astype("str").str.strip()
    return df


def drop_empty_rows(df):
    """Rows with every feature missing (65 in train, none in test)."""
    features = df.columns.difference([TARGET, "customer_id"])
    return df[~df[features].isna().all(axis=1)]


def invalid_value_rules(df):
    """(column, mask) pairs: True marks a value that cannot be true."""
    rules = [(c, df[c] < 0) for c in DAY_COLS + COUNT_COLS + AMOUNT_COLS]
    rules += [(c, df[c] >= PLACEHOLDER) for c in AMOUNT_COLS]
    mean, total, count = df["prior_mean_purchase_value"], df["prior_total_spend"], df["prior_purchase_count"]
    expected_mean = total / count.where(count > 0)
    rules += [("prior_mean_purchase_value", expected_mean.notna() & ~np.isclose(mean, expected_mean, rtol=1e-4, atol=TOL)),
              ("prior_max_purchase_value", df["prior_max_purchase_value"] > total + TOL),
              ("spend_365d", df["spend_365d"] > total + TOL),
              ("spend_365d", df["spend_365d"] < df["spend_180d"] - TOL)]
    return rules


def set_invalid_to_nan(df):
    df = df.copy()
    for col, mask in invalid_value_rules(df):
        df.loc[mask & df[col].notna(), col] = np.nan
    return df


def rebuild_from_identities(df):
    """Fill gaps that an exact identity between columns gives back."""
    df = df.copy()

    def fill(col, values, applies):
        hit = df[col].isna() & applies & values.notna()
        df.loc[hit, col] = values[hit]

    count, total, tenure = df["prior_purchase_count"], df["prior_total_spend"], df["customer_tenure_days"]
    fill("prior_mean_purchase_value", total / count.where(count > 0), count >= 1)
    fill("prior_max_purchase_value", total, count == 1)
    fill("days_since_previous_purchase", tenure, count == 1)
    fill("days_since_previous_purchase", (tenure - (count - 1) * df["prior_mean_gap_days"]).round(), count >= 2)
    fill("prior_mean_gap_days", (tenure - df["days_since_previous_purchase"]) / (count - 1), count >= 2)
    fill("spend_365d", df["spend_180d"], df["purchase_count_365d"] == df["purchase_count_180d"])
    fill("spend_365d", total, df["purchase_count_365d"] == count)
    return df


def clean(df):
    return rebuild_from_identities(set_invalid_to_nan(rename_and_type(df)))


def load_clean():
    """Clean train (empty rows dropped) and test, indexed by ID."""
    train = clean(drop_empty_rows(pd.read_csv(DATA_RAW / "train.csv", index_col="ID")))
    test = clean(pd.read_csv(DATA_RAW / "test.csv", index_col="ID"))
    return train, test
