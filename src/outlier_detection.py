"""Statistical outlier detection (SD, IQR, Z-score) and ML anomaly detection (Isolation Forest, LOF).

All detectors are UNSUPERVISED: they are fitted on the training features without the `Class` label.
Labels are used only afterwards to measure how many flagged transactions are actually fraud.
An outlier is an unusual transaction — not necessarily a fraudulent one.

Feature choice for the statistical methods (not blindly on every column):
  * V1..V28 — continuous PCA components, centred at 0 with roughly symmetric (but heavy-tailed) distributions,
    so mean/sd, IQR and z-scores are meaningful on them;
  * log1p(Amount) — Amount is extremely right-skewed; the log makes the SD/Z rules usable;
  * Time is EXCLUDED — it is elapsed seconds over two days with a day/night cycle; an 'extreme time' is not unusual.
A transaction's score is its most extreme standardised deviation across these features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from .preprocessing import PCA_FEATURES
from .utils import SEED

STAT_FEATURES = PCA_FEATURES + ["log_Amount"]


def stat_frame(X: pd.DataFrame) -> pd.DataFrame:
    out = X[PCA_FEATURES].copy()
    out["log_Amount"] = np.log1p(X["Amount"].clip(lower=0))
    return out


class SDMethod:
    """Flag if any feature lies outside mean ± k·sd (train statistics). Score = max |x - mean| / sd."""
    name = "Standard Deviation"

    def __init__(self, k: float = 5.0, features=STAT_FEATURES):
        self.k, self.features = k, list(features)

    def fit(self, X):
        F = stat_frame(X)[self.features]
        self.mean_, self.sd_ = F.mean(), F.std(ddof=0)
        return self

    def per_feature(self, X):
        return ((stat_frame(X)[self.features] - self.mean_) / self.sd_).abs()

    def score(self, X):
        return self.per_feature(X).max(axis=1).to_numpy()

    def predict(self, X):
        return (self.score(X) > self.k).astype(int)


class IQRMethod:
    """Flag if any feature lies outside [Q1 - k·IQR, Q3 + k·IQR]. Score = max distance beyond the box in IQR units."""
    name = "IQR"

    def __init__(self, k: float = 3.0, features=STAT_FEATURES):
        self.k, self.features = k, list(features)

    def fit(self, X):
        F = stat_frame(X)[self.features]
        self.q1_, self.q3_ = F.quantile(0.25), F.quantile(0.75)
        self.iqr_ = (self.q3_ - self.q1_).replace(0, 1e-9)
        return self

    def per_feature(self, X):
        F = stat_frame(X)[self.features]
        below = (self.q1_ - F) / self.iqr_
        above = (F - self.q3_) / self.iqr_
        return np.maximum(below, above).clip(lower=0)

    def score(self, X):
        return self.per_feature(X).max(axis=1).to_numpy()

    def predict(self, X):
        return (self.score(X) > self.k).astype(int)


class ZScoreMethod:
    """Robust (modified) z-score: z = 0.6745·(x - median) / MAD (Iglewicz & Hoaglin). Score = max |z|."""
    name = "Z-Score"

    def __init__(self, threshold: float = 8.0, features=STAT_FEATURES):
        self.threshold, self.features = threshold, list(features)

    def fit(self, X):
        F = stat_frame(X)[self.features]
        self.med_ = F.median()
        self.mad_ = (F - self.med_).abs().median().replace(0, 1e-9)
        return self

    def per_feature(self, X):
        return (0.6745 * (stat_frame(X)[self.features] - self.med_) / self.mad_).abs()

    def score(self, X):
        return self.per_feature(X).max(axis=1).to_numpy()

    def predict(self, X):
        return (self.score(X) > self.threshold).astype(int)


class IsolationForestDetector:
    """Isolation Forest on standardised V1..V28, log Amount (and Time). Score = -decision_function (higher = more anomalous)."""
    name = "Isolation Forest"

    def __init__(self, contamination: float | str = 0.002, n_estimators: int = 200, max_samples="auto",
                 include_time: bool = False, seed: int = SEED):
        self.params = dict(contamination=contamination, n_estimators=n_estimators, max_samples=max_samples)
        self.include_time, self.seed = include_time, seed

    def _frame(self, X):
        F = stat_frame(X)
        if self.include_time:
            F["Time"] = X["Time"]
        return F

    def fit(self, X):
        F = self._frame(X)
        self.scaler_ = StandardScaler().fit(F)
        self.model_ = IsolationForest(random_state=self.seed, n_jobs=-1, **self.params).fit(self.scaler_.transform(F))
        return self

    def score(self, X):
        return -self.model_.decision_function(self.scaler_.transform(self._frame(X)))

    def predict(self, X):
        return (self.model_.predict(self.scaler_.transform(self._frame(X))) == -1).astype(int)


class LOFDetector:
    """Local Outlier Factor (novelty mode) fitted on a training sample (LOF is O(n^2); sample size documented)."""
    name = "Local Outlier Factor"

    def __init__(self, n_neighbors: int = 35, contamination: float = 0.002, sample: int = 30000, seed: int = SEED):
        self.n_neighbors, self.contamination, self.sample, self.seed = n_neighbors, contamination, sample, seed

    def fit(self, X):
        F = stat_frame(X)
        if len(F) > self.sample:
            F = F.sample(self.sample, random_state=self.seed)
        self.scaler_ = StandardScaler().fit(F)
        self.model_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, contamination=self.contamination,
                                         novelty=True, n_jobs=-1).fit(self.scaler_.transform(F))
        return self

    def score(self, X):
        return -self.model_.decision_function(self.scaler_.transform(stat_frame(X)))

    def predict(self, X):
        return (self.model_.predict(self.scaler_.transform(stat_frame(X))) == -1).astype(int)


def make_detector(name: str, **kw):
    return {"Standard Deviation": SDMethod, "IQR": IQRMethod, "Z-Score": ZScoreMethod,
            "Isolation Forest": IsolationForestDetector, "Local Outlier Factor": LOFDetector}[name](**kw)


def calibrate_threshold(detector, X_train, flag_rate: float = 0.01) -> float:
    """Label-free threshold: the score quantile at which `flag_rate` of TRAINING transactions are flagged."""
    return float(np.quantile(detector.score(X_train), 1 - flag_rate))


def set_threshold(detector, value: float):
    if hasattr(detector, "k"):
        detector.k = value
    elif hasattr(detector, "threshold"):
        detector.threshold = value
    return detector


def flagged_table(X: pd.DataFrame, y, scores: np.ndarray, flags: np.ndarray, top_feature=None) -> pd.DataFrame:
    """Output table of flagged transactions (label column only for post-hoc comparison)."""
    out = X[["Time", "Amount"]].copy()
    out["anomaly_score"] = np.round(scores, 4)
    out["flag"] = np.where(flags == 1, "Suspicious (outlier)", "Normal")
    if top_feature is not None:
        out["most_extreme_feature"] = top_feature
    out["true_class (post-hoc)"] = np.asarray(y)
    return out.sort_values("anomaly_score", ascending=False)
