"""Draws the project pipeline chart: outputs/figures/00_pipeline.png (numbers are read from outputs/)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import utils as U  # noqa: E402


def draw() -> None:
    prep, cls = U.load_json("preprocessing.json"), U.load_json("classification_results.json")
    best = pd.DataFrame(cls["comparison"]).set_index("model").loc[cls["best_model"]]
    dup = prep["duplicates"]
    navy, light, mid = "#1b3a5c", "#eaf1fa", "#cfe0f4"
    fig, ax = plt.subplots(figsize=(13, 7.4))
    ax.set(xlim=(-0.7, 103.5), ylim=(0, 60))
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    def box(x, y, w, h, title, text, face=light):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=face, ec=navy, lw=1.4))
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=12.5, fontweight="bold", color=navy)
        ax.text(x + w / 2, y + h - 5, text, ha="center", va="top", fontsize=10.5, color="#222222", linespacing=1.35)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=17, lw=1.7, color=navy, shrinkA=0, shrinkB=0))

    # row 1: preparing the data
    top = [("1. Raw data", f"{prep['raw_shape'][0]:,} rows\n{prep['raw_shape'][1]} columns\n492 frauds"),
           ("2. Cleaning", f"{prep['missing_total']} missing values\n{dup['duplicates']:,} duplicates\nremoved"),
           ("3. Exploration", "Histograms, Q-Q,\nbox, line and\nscatter plots"),
           ("4. Split", f"80 % train: {prep['train_rows']:,}\n20 % test: {prep['test_rows']:,}\nstratified"),
           ("5. Preprocessing", "Scaling and class\nbalancing, fitted on\ntraining data only")]
    w, gap = 17.2, 3.5
    for i, (t, x) in enumerate(top):
        box(i * (w + gap), 45, w, 14.5, t, x)
        if i:
            arrow((i * (w + gap) - gap, 52.2), (i * (w + gap), 52.2))
    # row 2: the four techniques, fed by one line
    tech = [("Outlier detection", "Standard Deviation\nIQR, Z-Score\nIsolation Forest, LOF"),
            ("Classification", "Logistic Regression\nDecision Tree\nRandom Forest, XGBoost"),
            ("Clustering", "K-Means\nHierarchical"), ("Association rules", "Apriori")]
    ax.text(0, 39.8, "6. Data mining techniques", fontsize=12.5, fontweight="bold", color=navy, va="center")
    tw, tg = 22, 4
    centers = [i * (tw + tg) + tw / 2 for i in range(4)]
    last = 4 * (w + gap) + w / 2
    ax.plot([last, last], [45, 37], color=navy, lw=1.7)
    ax.plot([centers[0], last], [37, 37], color=navy, lw=1.7)
    evals = ["Precision, recall, F1\nROC / AUC", "Confusion matrix, F1\nROC and PR curves", "SSE\nSilhouette", "Support, confidence\nLift"]
    for i, (t, x) in enumerate(tech):
        arrow((centers[i], 37), (centers[i], 34))
        box(i * (tw + tg), 20.5, tw, 13.5, t, x, mid)
        ax.text(centers[i] + 0.8, 18.3, evals[i], fontsize=9.5, color="#444444", va="center", ha="left", linespacing=1.25)
        ax.plot([centers[i], centers[i]], [20.5, 15.5], color=navy, lw=1.7)
    ax.plot([centers[0], centers[3]], [15.5, 15.5], color=navy, lw=1.7)
    # row 3: comparison, best model, application
    end = [("7. Comparison", "Methods compared with\ntables, curves and charts"),
           ("8. Best model", f"{cls['best_model']}: F1 {best['f1']:.2f}\ncatches {int(best['tp'])} of {int(best['tp'] + best['fn'])} frauds"),
           ("9. Application", "Streamlit: load a CSV,\nrun, read the results")]
    ew, eg = 27, 9.5
    for i, (t, x) in enumerate(end):
        box(i * (ew + eg), 0.5, ew, 11.5, t, x)
        if i:
            arrow((i * (ew + eg) - eg, 6.2), (i * (ew + eg), 6.2))
    arrow((ew / 2, 15.5), (ew / 2, 12))
    U.save_fig(fig, "00_pipeline.png")


if __name__ == "__main__":
    draw()
