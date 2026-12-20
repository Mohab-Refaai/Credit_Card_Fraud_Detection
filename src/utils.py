"""Shared paths, seeding, plotting style and save helpers."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "creditcard.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
MODEL_DIR = ROOT / "outputs" / "models"
RESULT_DIR = ROOT / "outputs" / "results"

SEED = 42
TARGET = "Class"

# Validated categorical palette (colour-blind safe first three slots); fixed identity colours.
BLUE, ORANGE, AQUA, YELLOW, VIOLET, RED, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647", "#008a17"
GREY, TEXT, TEXT2 = "#9a9a9a", "#191919", "#666666"
CLASS_COLORS = {0: BLUE, 1: ORANGE}
CLASS_NAMES = {0: "Legitimate", 1: "Fraud"}
SERIES = [BLUE, ORANGE, AQUA, YELLOW, VIOLET, GREEN, RED, "#ee7fac"]


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR, RESULT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 140, "savefig.bbox": "tight",
        "axes.edgecolor": "#cccccc", "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
        "xtick.color": TEXT2, "ytick.color": TEXT2, "grid.color": "#ececec", "lines.linewidth": 2,
        "legend.frameon": False, "axes.prop_cycle": plt.cycler(color=SERIES),
    })


def save_fig(fig, name: str, close: bool = True) -> Path:
    ensure_dirs()
    path = FIG_DIR / name
    fig.savefig(path)
    if close:
        plt.close(fig)
    return path


def save_table(df: pd.DataFrame, name: str, index: bool = True) -> Path:
    ensure_dirs()
    path = TABLE_DIR / name
    df.to_csv(path, index=index)
    return path


def save_json(obj, name: str) -> Path:
    ensure_dirs()
    path = RESULT_DIR / name
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return path


def load_json(name: str):
    path = RESULT_DIR / name
    return json.loads(path.read_text()) if path.exists() else None
