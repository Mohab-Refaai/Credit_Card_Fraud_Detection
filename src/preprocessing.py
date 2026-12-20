"""Data cleaning and leakage-safe preprocessing.

Order used in the project:
  1. inspect (missing values, constant / ID-like columns, inconsistent strings, impossible values)
  2. remove exact duplicate rows  (BEFORE splitting, so identical rows cannot sit in both train and test)
  3. stratified train/test split  (80/20, seed 42)
  4. every transformation (imputer, scaler) is fitted on the TRAIN split only, inside sklearn Pipelines.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, StandardScaler

from .utils import SEED, TARGET

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURES = ["Time"] + PCA_FEATURES + ["Amount"]


# ----------------------------------------------------------------------------------------------- inspection
def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    """isnull().sum() and percentage per column."""
    return pd.DataFrame({"missing": df.isnull().sum(), "missing_pct": (df.isnull().mean() * 100).round(4)})


def constant_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if df[c].nunique(dropna=False) <= 1]


def id_like_columns(df: pd.DataFrame) -> list[str]:
    """Columns whose values are unique per row and monotonically increasing integers (row identifiers)."""
    out = []
    for c in df.columns:
        s = df[c]
        if c != TARGET and s.is_unique and pd.api.types.is_integer_dtype(s) and s.is_monotonic_increasing:
            out.append(c)
    return out


def text_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]


def clean_text(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Strip whitespace / unify case for any string column (the original dataset has none)."""
    df = df.copy()
    changed = {}
    for c in text_columns(df):
        before = df[c].astype(str)
        df[c] = before.str.strip().str.lower()
        changed[c] = int((before != df[c]).sum())
    return df, changed


def impossible_values(df: pd.DataFrame) -> dict:
    """Domain checks: negative amount or time, time beyond the 2-day window, non-binary target."""
    return {"negative_amount": int((df["Amount"] < 0).sum()), "negative_time": int((df["Time"] < 0).sum()),
            "time_over_48h": int((df["Time"] > 48 * 3600).sum()),
            "non_binary_class": int((~df[TARGET].isin([0, 1])).sum()),
            "non_finite": int((~np.isfinite(df[FEATURES].to_numpy())).sum())}


def iqr_outlier_counts(df: pd.DataFrame, cols: list[str], k: float = 1.5) -> pd.DataFrame:
    q1, q3 = df[cols].quantile(0.25), df[cols].quantile(0.75)
    iqr = q3 - q1
    out = (df[cols] < q1 - k * iqr) | (df[cols] > q3 + k * iqr)
    return pd.DataFrame({"iqr_outliers": out.sum(), "iqr_outlier_pct": (out.mean() * 100).round(3),
                         "skewness": df[cols].skew().round(3)}).sort_values("iqr_outliers", ascending=False)


def remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    n_dup = int(df.duplicated().sum())
    by_class = df[df.duplicated()][TARGET].value_counts().to_dict()
    clean = df.drop_duplicates().reset_index(drop=True)
    return clean, {"rows_before": int(len(df)), "duplicates": n_dup, "duplicates_by_class": {int(k): int(v) for k, v in by_class.items()},
                   "rows_after": int(len(clean))}


def arrange(df: pd.DataFrame) -> pd.DataFrame:
    """Features in columns (Time, V1..V28, Amount, Class), one transaction per row, named index."""
    df = df[FEATURES + [TARGET]].copy()
    df[FEATURES] = df[FEATURES].astype("float64")
    df[TARGET] = df[TARGET].astype("int64")
    df.index = pd.RangeIndex(len(df), name="transaction_id")
    return df


# ----------------------------------------------------------------------------------------------- split & pipelines
def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def make_preprocessor(scaling: str = "standard", log_amount: bool = False) -> ColumnTransformer:
    """Median imputer (+ optional scaler) inside a ColumnTransformer; fitted later on train data only.

    scaling: 'none' | 'standard' | 'minmax'. Median imputation is a safeguard (the dataset has no missing values)
    and is the right choice for the skewed Amount feature.
    """
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scaling == "standard":
        steps.append(("scale", StandardScaler()))
    elif scaling == "minmax":
        steps.append(("scale", MinMaxScaler()))
    elif scaling != "none":
        raise ValueError(f"Unknown scaling '{scaling}'")
    amount_steps = ([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))] if log_amount else []) + steps
    return ColumnTransformer([("time_pca", Pipeline(steps), ["Time"] + PCA_FEATURES),
                              ("amount", Pipeline(amount_steps), ["Amount"])], verbose_feature_names_out=False)


def processed_versions(X_train: pd.DataFrame, X_test: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Unscaled / StandardScaler / MinMaxScaler versions (each fitted on X_train only)."""
    out = {}
    for name in ("none", "standard", "minmax"):
        pre = make_preprocessor(name).fit(X_train)
        cols = pre.get_feature_names_out()
        out[name] = (pd.DataFrame(pre.transform(X_train), columns=cols, index=X_train.index),
                     pd.DataFrame(pre.transform(X_test), columns=cols, index=X_test.index))
    return out
