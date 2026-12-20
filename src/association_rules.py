"""Exploratory association-rule mining (Apriori) on interpretable, discretised transaction attributes.

The PCA components V1..V28 are anonymised, so rules on them would be uninterpretable. Items are built only from:
  * Amount bin           (quantile-based bins of the transaction amount, edges fitted on training data)
  * Time of day          (hour = (Time mod 86400) / 3600 -> night / morning / afternoon / evening; the dataset
                          starts at an unknown clock time, so 'hour' is relative to the first transaction)
  * Day                  (day 1 / day 2 of the two-day collection window)
  * Unusual-amount flag  (amount above the 99th percentile of training amounts)
  * Isolation-Forest flag (unsupervised anomaly flag; does not use Class)
`Class` is NOT an item. Fraud rates of rule antecedents may be reported afterwards for exploration only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

AMOUNT_LABELS = ["amount_very_low", "amount_low", "amount_medium", "amount_high", "amount_very_high"]


def fit_amount_edges(amount_train: pd.Series) -> np.ndarray:
    q = amount_train.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
    return np.concatenate([[-np.inf], q, [np.inf]])


def period_of_day(time_s: pd.Series) -> pd.Series:
    hour = (time_s % 86400) / 3600
    return pd.cut(hour, [0, 6, 12, 18, 24.01], right=False, labels=["night_0-6h", "morning_6-12h", "afternoon_12-18h", "evening_18-24h"])


def build_basket(X: pd.DataFrame, amount_edges: np.ndarray, p99_amount: float, anomaly_flag=None) -> pd.DataFrame:
    """One-hot basket table: one row per transaction, one boolean column per item."""
    items = pd.DataFrame(index=X.index)
    items["amount"] = pd.cut(X["Amount"], amount_edges, labels=AMOUNT_LABELS)
    items["period"] = period_of_day(X["Time"])
    items["day"] = np.where(X["Time"] < 86400, "day_1", "day_2")
    basket = pd.get_dummies(items, prefix="", prefix_sep="").astype(bool)
    basket["amount_above_p99"] = (X["Amount"] > p99_amount).to_numpy()
    if anomaly_flag is not None:
        basket["isolation_forest_anomaly"] = np.asarray(anomaly_flag).astype(bool)
    return basket


def mine_rules(basket: pd.DataFrame, min_support: float = 0.01, min_confidence: float = 0.3, max_len: int = 3,
               max_rules: int | None = None):
    itemsets = apriori(basket, min_support=min_support, use_colnames=True, max_len=max_len)
    if itemsets.empty:
        return itemsets, pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
    rules = rules.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)
    fmt = lambda s: ", ".join(sorted(s))
    itemsets = itemsets.assign(itemset=itemsets.itemsets.map(fmt), length=itemsets.itemsets.map(len))
    rules = rules.assign(antecedents=rules.antecedents.map(fmt), consequents=rules.consequents.map(fmt))
    rules = rules[["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]]
    if max_rules:
        rules = rules.head(max_rules)
    return itemsets.sort_values("support", ascending=False)[["itemset", "length", "support"]], rules


def antecedent_fraud_rate(basket: pd.DataFrame, y, antecedents: str) -> tuple[int, float]:
    """Exploratory: how many transactions match the antecedent, and their actual fraud rate (Class used only here)."""
    cols = [c.strip() for c in antecedents.split(",")]
    mask = basket[cols].all(axis=1).to_numpy()
    yy = np.asarray(y)
    return int(mask.sum()), float(yy[mask].mean() * 100) if mask.any() else float("nan")
