"""Exploratory and result visualisations. Every function returns a matplotlib Figure (saved by the caller)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .utils import AQUA, BLUE, CLASS_COLORS, CLASS_NAMES, GREY, ORANGE, RED, SERIES, TARGET, TEXT2


def class_bar_pie(df: pd.DataFrame):
    counts = df[TARGET].value_counts().sort_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    bars = axes[0].bar([CLASS_NAMES[i] for i in counts.index], counts.values, color=[CLASS_COLORS[i] for i in counts.index], width=0.55)
    axes[0].set_yscale("log")
    for b, v in zip(bars, counts.values):
        axes[0].text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,}\n({v / counts.sum() * 100:.3f}%)", ha="center", fontsize=10)
    axes[0].set(ylabel="Transactions (log scale)", title="Class distribution (bar, log scale)")
    axes[0].set_ylim(1, counts.max() * 8)
    axes[1].pie(counts.values, labels=[f"{CLASS_NAMES[i]}\n{v / counts.sum() * 100:.3f}%" for i, v in counts.items()],
                colors=[CLASS_COLORS[i] for i in counts.index], startangle=90, explode=(0, 0.15),
                wedgeprops=dict(edgecolor="white", linewidth=2))
    axes[1].set_title("Class distribution (pie)")
    return fig


def histograms(df: pd.DataFrame, cols=("Time", "Amount", "V1", "V4", "V10", "V12", "V14", "V17", "V28")):
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    for ax, c in zip(axes.ravel(), cols):
        data = df[c]
        ax.hist(data, bins=80, color=BLUE, edgecolor="white", linewidth=0.3, log=(c != "Time"))
        ax.set_title(f"{c} (skew {stats.skew(data):.2f})", fontsize=10)
        ax.set_ylabel("count (log)" if c != "Time" else "count")
    fig.suptitle("Histograms of numerical features", fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    return fig


def qq_plots(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (label, data) in zip(axes, [("Amount", df["Amount"]), ("log1p(Amount)", np.log1p(df["Amount"])), ("V14", df["V14"])]):
        sample = data.sample(min(20000, len(data)), random_state=0)
        (osm, osr), (slope, inter, r) = stats.probplot(sample, dist="norm")
        ax.scatter(osm, osr, s=3, color=BLUE, alpha=0.4)
        ax.plot(osm, slope * osm + inter, color=ORANGE, lw=1.5)
        ax.set(title=f"Q-Q plot: {label} (r = {r:.3f})", xlabel="Theoretical normal quantiles", ylabel="Sample quantiles")
    return fig


def boxplots(df: pd.DataFrame, cols, title: str, log_amount: bool = False):
    data = df[cols].copy()
    if log_amount and "Amount" in data:
        data["Amount"] = np.log1p(data["Amount"])
        data = data.rename(columns={"Amount": "log1p(Amount)"})
    fig, ax = plt.subplots(figsize=(max(10, 0.55 * len(cols)), 4.8))
    ax.boxplot([data[c] for c in data.columns], widths=0.6, showfliers=True,
               flierprops=dict(marker="o", markersize=1.5, alpha=0.3, markerfacecolor=ORANGE, markeredgecolor="none"),
               medianprops=dict(color=BLUE, linewidth=2))
    ax.set_xticks(range(1, len(data.columns) + 1), data.columns, rotation=45, ha="right")
    ax.set_title(title)
    ax.set_ylabel("value")
    return fig


def correlation_heatmap(df: pd.DataFrame):
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, linewidths=0.2, ax=ax,
                cbar_kws={"label": "Pearson correlation", "shrink": 0.7})
    ax.set_title("Correlation heatmap (V1..V28 are PCA components, hence ~0 among themselves)")
    return fig


def amount_distribution(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for c in (0, 1):
        a = df.loc[df[TARGET] == c, "Amount"]
        axes[0].hist(np.log1p(a), bins=60, density=True, alpha=0.6, color=CLASS_COLORS[c], label=f"{CLASS_NAMES[c]} (median {a.median():.2f})")
    axes[0].set(xlabel="log1p(Amount)", ylabel="density", title="Transaction Amount distribution by class")
    axes[0].legend()
    data = [np.log1p(df.loc[df[TARGET] == c, "Amount"]) for c in (0, 1)]
    bp = axes[1].boxplot(data, widths=0.5, patch_artist=True, medianprops=dict(color="black"))
    for patch, c in zip(bp["boxes"], (0, 1)):
        patch.set_facecolor(CLASS_COLORS[c])
        patch.set_alpha(0.6)
    axes[1].set_xticks([1, 2], [CLASS_NAMES[0], CLASS_NAMES[1]])
    axes[1].set(ylabel="log1p(Amount)", title="Amount by class (box plot)")
    return fig


def time_analysis(df: pd.DataFrame):
    hours = (df["Time"] // 3600).astype(int)
    counts = df.groupby(hours).size()
    fraud = df[df[TARGET] == 1].groupby(hours[df[TARGET] == 1]).size().reindex(counts.index, fill_value=0)
    rate = fraud / counts * 100
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)
    axes[0].plot(counts.index, counts.values, color=BLUE, label="transactions per hour")
    axes[0].plot(counts.index, counts.rolling(6, center=True, min_periods=1).mean(), color=ORANGE, label="6-hour rolling mean")
    axes[0].set(ylabel="transactions", title="Transaction activity over elapsed time (hours since first transaction)")
    axes[0].legend()
    axes[1].bar(fraud.index, fraud.values, color=ORANGE, width=0.8, label="fraud per hour")
    axes[1].set(ylabel="fraud count", title="Fraud transactions per elapsed hour")
    m, s = rate.mean(), rate.std()
    axes[2].plot(rate.index, rate.values, color=RED, marker="o", ms=3, label="fraud rate per hour (%)")
    axes[2].plot(rate.index, rate.rolling(6, center=True, min_periods=1).mean(), color=BLUE, label="6-hour rolling mean")
    axes[2].axhline(m, color=TEXT2, lw=1, label="mean")
    axes[2].axhline(m + 3 * s, color=GREY, ls="--", lw=1, label="control limits (mean ± 3 sd)")
    axes[2].axhline(max(m - 3 * s, 0), color=GREY, ls="--", lw=1)
    axes[2].set(xlabel="hours elapsed since the first transaction (not calendar time)", ylabel="fraud rate (%)",
                title="Fraud rate per hour with rolling mean and control limits")
    axes[2].legend(fontsize=8, ncol=4)
    fig.tight_layout()
    return fig


def scatter_by_class(df: pd.DataFrame, x="V14", y="V17", n_legit=20000, seed=0):
    legit = df[df[TARGET] == 0].sample(min(n_legit, (df[TARGET] == 0).sum()), random_state=seed)
    fraud = df[df[TARGET] == 1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(legit[x], legit[y], s=4, alpha=0.3, color=BLUE, label=f"Legitimate (random sample of {len(legit):,})")
    ax.scatter(fraud[x], fraud[y], s=10, alpha=0.8, color=ORANGE, label=f"Fraud (all {len(fraud):,})")
    ax.set(xlabel=x, ylabel=y, title=f"Exploratory scatter: {x} vs {y} coloured by true class")
    ax.legend()
    return fig


def bubble_by_class(df: pd.DataFrame, x="V12", y="V10", n_legit=4000, seed=0):
    legit = df[df[TARGET] == 0].sample(min(n_legit, (df[TARGET] == 0).sum()), random_state=seed)
    fraud = df[df[TARGET] == 1]
    fig, ax = plt.subplots(figsize=(8, 6))
    for d, c, lab in ((legit, BLUE, "Legitimate (sample)"), (fraud, ORANGE, "Fraud")):
        ax.scatter(d[x], d[y], s=5 + 60 * np.log1p(d["Amount"]) / np.log1p(df["Amount"].max()) * 5, alpha=0.4,
                   color=c, edgecolor="white", linewidth=0.3, label=lab)
    ax.set(xlabel=x, ylabel=y, title=f"Bubble plot: {x} vs {y}, bubble size = log(Amount)")
    ax.legend()
    return fig


def fraud_vs_legit(df: pd.DataFrame):
    feats = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
    std = df[feats].std()
    diff = ((df.loc[df[TARGET] == 1, feats].mean() - df.loc[df[TARGET] == 0, feats].mean()) / std).sort_values()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.4]})
    axes[0].barh(diff.index, diff.values, color=[ORANGE if v > 0 else BLUE for v in diff.values])
    axes[0].set(xlabel="(mean fraud - mean legitimate) / sd", title="Standardised mean difference, fraud vs legitimate")
    top = diff.abs().sort_values(ascending=False).index[:6].tolist()
    long = df[top + [TARGET]].melt(id_vars=TARGET, var_name="feature")
    long["class"] = long[TARGET].map(CLASS_NAMES)
    sns.boxplot(data=long, x="feature", y="value", hue="class", palette={"Legitimate": BLUE, "Fraud": ORANGE},
                fliersize=0.5, ax=axes[1])
    axes[1].set_ylim(-25, 15)
    axes[1].set_title("Six most different features by class (y clipped to [-25, 15])")
    fig.tight_layout()
    return fig


def score_histogram(scores: np.ndarray, y, threshold: float, title: str, xlabel: str, log_y: bool = True):
    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    hi = np.percentile(scores, 99.95)
    bins = np.linspace(np.min(scores), max(hi, threshold * 1.1), 80)
    ax.hist(scores[y == 0], bins=bins, color=BLUE, alpha=0.6, label="Legitimate (label shown after detection)", log=log_y)
    ax.hist(scores[y == 1], bins=bins, color=ORANGE, alpha=0.8, label="Fraud", log=log_y)
    ax.axvline(threshold, color="black", ls="--", lw=1.5, label=f"threshold = {threshold:g}")
    ax.set(xlabel=xlabel, ylabel="transactions" + (" (log)" if log_y else ""), title=title)
    ax.legend(fontsize=8)
    return fig


def cluster_pca(P: np.ndarray, labels: np.ndarray, evr, title: str, y=None):
    fig, axes = plt.subplots(1, 2 if y is not None else 1, figsize=(14 if y is not None else 8, 5.5))
    axes = np.atleast_1d(axes)
    for c in np.unique(labels):
        m = labels == c
        axes[0].scatter(P[m, 0], P[m, 1], s=4, alpha=0.5, color=SERIES[c % len(SERIES)], label=f"cluster {c} (n={m.sum():,})")
    axes[0].set(xlabel=f"PC1 ({evr[0] * 100:.1f}%)", ylabel=f"PC2 ({evr[1] * 100:.1f}%)", title=title)
    axes[0].legend(fontsize=8, markerscale=3)
    if y is not None:
        y = np.asarray(y)
        axes[1].scatter(P[y == 0, 0], P[y == 0, 1], s=3, alpha=0.25, color=GREY, label="Legitimate")
        axes[1].scatter(P[y == 1, 0], P[y == 1, 1], s=12, alpha=0.9, color=ORANGE, label="Fraud")
        axes[1].set(xlabel="PC1", ylabel="PC2", title="Same projection, true labels (shown only after clustering)")
        axes[1].legend(fontsize=8, markerscale=2)
    fig.tight_layout()
    return fig


def metric_bars(table: pd.DataFrame, metrics, title: str, colors=None):
    names = table.index.tolist()
    fig, ax = plt.subplots(figsize=(max(9, 1.6 * len(metrics) + 2), 4.6))
    xs = np.arange(len(metrics))
    bw = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = table.loc[n, metrics].astype(float).to_numpy()
        ax.bar(xs + i * bw, vals, bw * 0.92, label=n, color=(colors or {}).get(n, SERIES[i % len(SERIES)]))
    ax.set_xticks(xs + bw * (len(names) - 1) / 2, metrics)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.legend(ncol=min(5, len(names)), fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.09))
    return fig


MODEL_COLORS = {"Logistic Regression": BLUE, "Decision Tree": ORANGE, "Random Forest": AQUA, "XGBoost": "#6a4ce2",
                "HistGradientBoosting": "#6a4ce2", "Standard Deviation": BLUE, "IQR": ORANGE, "Z-Score": AQUA,
                "Isolation Forest": "#6a4ce2", "Local Outlier Factor": "#f2a600", "K-Means": BLUE, "Hierarchical": ORANGE}
