"""Evaluation metrics and evaluation plots (confusion matrix, ROC, precision-recall)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)

from .utils import GREY, TEXT


def binary_metrics(y_true, y_pred, y_score=None) -> dict:
    """Accuracy + fraud-class (positive = 1) precision / recall / F1, ROC-AUC and PR-AUC (average precision)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "precision": precision_score(y_true, y_pred, zero_division=0),
           "recall": recall_score(y_true, y_pred, zero_division=0),
           "f1": f1_score(y_true, y_pred, zero_division=0),
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    if y_score is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def best_f1_threshold(y_true, y_score) -> tuple[float, float]:
    """Threshold maximising F1 on the given (training / CV) predictions."""
    p, r, t = precision_recall_curve(y_true, y_score)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    return float(t[i]), float(f1[i])


def threshold_table(y_true, y_score, thresholds=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        m = binary_metrics(y_true, (np.asarray(y_score) >= t).astype(int))
        rows.append({"threshold": t, **{k: m[k] for k in ("precision", "recall", "f1", "fp", "fn")}})
    return pd.DataFrame(rows)


def plot_confusion(ax, cm: np.ndarray, title: str, labels=("Legitimate", "Fraud")) -> None:
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cmn[i, j] * 100:.1f}%)", ha="center", va="center", fontsize=10,
                    color="white" if cmn[i, j] > 0.6 else TEXT)
    ax.set_xticks([0, 1], [f"Pred. {labels[0]}", f"Pred. {labels[1]}"])
    ax.set_yticks([0, 1], [f"True {labels[0]}", f"True {labels[1]}"])
    ax.set_title(title, fontsize=10)
    ax.grid(False)


def plot_roc_pr(curves: dict[str, tuple], colors: dict[str, str], title_suffix: str = ""):
    """curves: name -> (y_true, y_score). Returns a figure with ROC and PR curves on shared axes."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (y, s) in curves.items():
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, color=colors.get(name), label=f"{name} (AUC {roc_auc_score(y, s):.3f})")
        p, r, _ = precision_recall_curve(y, s)
        axes[1].plot(r, p, color=colors.get(name), label=f"{name} (AP {average_precision_score(y, s):.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color=GREY, lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (fraud recall)", title=f"ROC curves{title_suffix}")
    prev = float(np.mean(next(iter(curves.values()))[0]))
    axes[1].axhline(prev, ls=":", color=GREY, lw=1, label=f"Fraud prevalence ({prev * 100:.2f}%)")
    axes[1].set(xlabel="Recall (fraud)", ylabel="Precision (fraud)", title=f"Precision-Recall curves{title_suffix}")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "upper right")
    return fig
