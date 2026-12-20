"""Supervised fraud classification with leakage-safe imbalance handling.

Every model is an imbalanced-learn Pipeline: preprocessing (fitted on train only) -> optional resampler
(SMOTE / random undersampling — applied ONLY while fitting, i.e. only to training data) -> classifier.
The test set is never resampled and keeps the original class distribution.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from .evaluation import binary_metrics
from .preprocessing import make_preprocessor
from .utils import SEED

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:  # pragma: no cover
    HAS_XGB = False

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost" if HAS_XGB else "HistGradientBoosting"]
IMBALANCE = ["None", "Class weights", "SMOTE", "Random undersampling"]
SCALE_FOR = {"Logistic Regression": "standard"}   # trees are scale-invariant: no scaler needed


def make_classifier(name: str, class_weight: bool, pos_weight: float = 1.0, seed: int = SEED, **params):
    cw = "balanced" if class_weight else None
    if name == "Logistic Regression":
        return LogisticRegression(C=params.get("C", 1.0), class_weight=cw, max_iter=2000, random_state=seed)
    if name == "Decision Tree":
        return DecisionTreeClassifier(max_depth=params.get("max_depth", 8), min_samples_leaf=params.get("min_samples_leaf", 5),
                                      class_weight=cw, random_state=seed)
    if name == "Random Forest":
        return RandomForestClassifier(n_estimators=params.get("n_estimators", 200), max_depth=params.get("max_depth"),
                                      min_samples_leaf=params.get("min_samples_leaf", 1),
                                      class_weight="balanced_subsample" if class_weight else None, n_jobs=-1, random_state=seed)
    if name == "XGBoost":
        return XGBClassifier(n_estimators=params.get("n_estimators", 400), max_depth=params.get("max_depth", 5),
                             learning_rate=params.get("learning_rate", 0.05), subsample=0.9, colsample_bytree=0.8,
                             scale_pos_weight=pos_weight if class_weight else 1.0, eval_metric="aucpr",
                             tree_method="hist", n_jobs=-1, random_state=seed)
    if name == "HistGradientBoosting":
        return HistGradientBoostingClassifier(max_iter=params.get("n_estimators", 300), learning_rate=params.get("learning_rate", 0.05),
                                              class_weight="balanced" if class_weight else None, random_state=seed)
    raise ValueError(f"Unknown model {name}")


def make_pipeline(name: str, imbalance: str = "None", scaling: str | None = None, pos_weight: float = 1.0,
                  seed: int = SEED, **params) -> ImbPipeline:
    scaling = scaling or SCALE_FOR.get(name, "none")
    steps = [("prep", make_preprocessor(scaling))]
    if imbalance == "SMOTE":
        steps.append(("resample", SMOTE(random_state=seed)))
    elif imbalance == "Random undersampling":
        steps.append(("resample", RandomUnderSampler(random_state=seed)))
    elif imbalance not in ("None", "Class weights"):
        raise ValueError(f"Unknown imbalance option {imbalance}")
    steps.append(("clf", make_classifier(name, imbalance == "Class weights", pos_weight, seed, **params)))
    return ImbPipeline(steps)


def fit_evaluate(name, imbalance, X_train, y_train, X_test, y_test, threshold: float = 0.5, scaling=None, **params):
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    pipe = make_pipeline(name, imbalance, scaling, pos_weight, **params)
    t0 = time.time()
    pipe.fit(X_train, y_train)
    fit_s = time.time() - t0
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    m = binary_metrics(y_test, pred, proba)
    m.update(model=name, imbalance=imbalance, scaling=scaling or SCALE_FOR.get(name, "none"), threshold=threshold, fit_seconds=fit_s)
    return pipe, proba, m


def predictions_table(X_test: pd.DataFrame, y_test, proba, threshold: float = 0.5) -> pd.DataFrame:
    out = X_test[["Time", "Amount"]].copy()
    out["true_class"] = np.asarray(y_test)
    out["fraud_probability"] = np.round(proba, 6)
    out["prediction"] = np.where(proba >= threshold, "Predicted Fraud", "Predicted Legitimate")
    return out
