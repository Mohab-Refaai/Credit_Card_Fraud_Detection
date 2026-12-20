"""Unsupervised clustering: K-Means and Agglomerative (hierarchical) clustering.

`Class` is never an input. Fraud labels are only joined afterwards to describe the clusters (exploratory).
Hierarchical clustering is O(n^2) in memory, so it runs on a reproducible stratified-free random sample (documented).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from .preprocessing import PCA_FEATURES
from .utils import SEED

CLUSTER_FEATURES = PCA_FEATURES + ["log_Amount", "Time"]


def cluster_frame(X: pd.DataFrame) -> pd.DataFrame:
    F = X[PCA_FEATURES].copy()
    F["log_Amount"] = np.log1p(X["Amount"].clip(lower=0))
    F["Time"] = X["Time"]
    return F


def scale(F: pd.DataFrame, how: str = "standard"):
    if how == "none":
        return F.to_numpy(), None
    sc = (StandardScaler() if how == "standard" else MinMaxScaler()).fit(F)
    return sc.transform(F), sc


def sse(X: np.ndarray, labels: np.ndarray) -> float:
    return float(sum(((X[labels == c] - X[labels == c].mean(0)) ** 2).sum() for c in np.unique(labels)))


def kmeans_sweep(X: np.ndarray, ks=range(2, 11), sil_sample: int = 10000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sil_sample, len(X)), replace=False)
    rows = []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=seed).fit(X)
        rows.append({"k": k, "sse_inertia": km.inertia_, "silhouette_sample": silhouette_score(X[idx], km.labels_[idx])})
    return pd.DataFrame(rows)


def run_kmeans(X: np.ndarray, k: int, seed: int = SEED):
    return KMeans(k, n_init=10, random_state=seed).fit(X)


def run_hierarchical(X: np.ndarray, k: int, linkage_method: str = "ward"):
    return AgglomerativeClustering(n_clusters=k, linkage=linkage_method).fit(X)


def cluster_scores(X: np.ndarray, labels: np.ndarray, sil_sample: int = 10000, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sil_sample, len(X)), replace=False)
    ok = len(np.unique(labels[idx])) > 1
    return {"sse": sse(X, labels), "silhouette": float(silhouette_score(X[idx], labels[idx])) if ok else float("nan"),
            "davies_bouldin": float(davies_bouldin_score(X, labels)) if len(np.unique(labels)) > 1 else float("nan"),
            "sizes": np.bincount(labels).tolist()}


def profile(F: pd.DataFrame, labels: np.ndarray, y=None) -> pd.DataFrame:
    """Mean of interpretable features per cluster; fraud rate joined AFTER clustering (exploratory only)."""
    prof = pd.DataFrame({"size": pd.Series(labels).value_counts().sort_index()})
    raw = F.assign(Amount=np.expm1(F["log_Amount"]), Time_hours=F["Time"] / 3600)
    for c in ["Amount", "Time_hours", "V1", "V2", "V3", "V4", "V10", "V12", "V14", "V17"]:
        prof[f"mean_{c}"] = raw[c].groupby(labels).mean()
    if y is not None:
        yy = np.asarray(y)
        prof["fraud_count"] = pd.Series(yy).groupby(labels).sum()
        prof["fraud_rate_pct"] = (pd.Series(yy).groupby(labels).mean() * 100).round(3)
    prof.index.name = "cluster"
    return prof


def pca_2d(X: np.ndarray, seed: int = SEED):
    p = PCA(2, random_state=seed).fit(X)
    return p.transform(X), p.explained_variance_ratio_


def dendrogram_linkage(X: np.ndarray, method: str = "ward"):
    return linkage(X, method=method)
