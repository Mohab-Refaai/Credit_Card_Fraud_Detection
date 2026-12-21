"""Hyper-parameter tuning (regularisation strength) of the tree models.

For every candidate setting: 3-fold stratified cross-validation on the TRAINING split only, recording the mean
training-fold PR-AUC and the mean validation-fold PR-AUC; gap = train - validation.
Selection rule: among the settings whose CV PR-AUC is within TOL of the best CV PR-AUC, take the one with the
smallest train-CV gap (simplest model that generalises as well). The test set is not used here.
Output: outputs/tables/regularization_search.csv, outputs/results/regularization.json
Usage : python -m src.regularization
"""
from __future__ import annotations

import itertools
import json

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate

from . import classification as clf, preprocessing as pp, utils as U
from .data_loader import load_dataset

TOL = 0.01
IMBALANCE = {"Decision Tree": "None", "Random Forest": "None", "XGBoost": "Class weights"}   # options chosen by CV in the notebook
GRIDS = {
    "Decision Tree": {"max_depth": [4, 5, 6, 8], "min_samples_leaf": [20, 50, 100], "ccp_alpha": [0.0]},
    "Random Forest": {"n_estimators": [200], "max_depth": [6, 10, 14], "min_samples_leaf": [5, 20], "max_features": ["sqrt"]},
    "XGBoost": {"n_estimators": [300], "max_depth": [2, 3, 4], "learning_rate": [0.05], "min_child_weight": [5, 20],
                "reg_lambda": [5.0, 20.0], "gamma": [1.0], "subsample": [0.8], "colsample_bytree": [0.7]},
}
# second, stronger XGBoost grid (fewer / shallower trees, bigger leaves, stronger penalties)
EXTRA = {"XGBoost": {"n_estimators": [150, 300], "max_depth": [3, 4], "learning_rate": [0.05], "min_child_weight": [50, 100],
                     "reg_lambda": [50.0], "gamma": [5.0], "subsample": [0.7], "colsample_bytree": [0.5]}}


def main(only: list[str] | None = None) -> None:
    U.set_seed()
    data = pp.arrange(pp.remove_duplicates(load_dataset())[0])
    X_train, _, y_train, _ = pp.split(data, test_size=0.2)
    pos_w = float((y_train == 0).sum() / (y_train == 1).sum())
    cv = StratifiedKFold(3, shuffle=True, random_state=U.SEED)
    rows, chosen = [], {}
    prev = U.load_json("regularization.json") if only else None
    if prev:
        chosen = prev["chosen"]
        rows = [r for r in pd.read_csv(U.TABLE_DIR / "regularization_search.csv").to_dict("records") if r["model"] not in only]
    for name, grid in GRIDS.items():
        if only and name not in only:
            continue
        keys = list(grid)
        candidates = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
        if name in EXTRA:
            candidates += [dict(zip(list(EXTRA[name]), v)) for v in itertools.product(*EXTRA[name].values())]
        candidates.insert(0, dict(clf.BASELINE[name]))           # starting point of the grid
        for i, params in enumerate(candidates):
            pipe = clf.make_pipeline(name, IMBALANCE[name], pos_weight=pos_w, **params)
            s = cross_validate(pipe, X_train, y_train, cv=cv, scoring="average_precision", return_train_score=True, n_jobs=1)
            r = {"model": name, "setting": f"candidate {i}", "params": json.dumps(params),
                 "train_pr_auc": s["train_score"].mean(), "cv_pr_auc": s["test_score"].mean(), "cv_std": s["test_score"].std()}
            r["gap"] = r["train_pr_auc"] - r["cv_pr_auc"]
            rows.append(r)
            print(f"{name:14s} {r['setting']:13s} train {r['train_pr_auc']:.4f} cv {r['cv_pr_auc']:.4f} gap {r['gap']:.4f} {params}", flush=True)
        res = pd.DataFrame([r for r in rows if r["model"] == name and True])
        ok = res[res.cv_pr_auc >= res.cv_pr_auc.max() - TOL]
        best = ok.loc[ok.gap.idxmin()]
        chosen[name] = json.loads(best.params)
        print(f"==> {name}: {chosen[name]} (cv {best.cv_pr_auc:.4f}, gap {best.gap:.4f})", flush=True)
    table = pd.DataFrame(rows)
    U.save_table(table.round(5), "regularization_search.csv", index=False)
    U.save_json({"rule": f"min train-CV gap among settings with CV PR-AUC >= best - {TOL}", "chosen": chosen,
                 "imbalance": IMBALANCE}, "regularization.json")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or None)
