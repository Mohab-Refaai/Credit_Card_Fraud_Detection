"""Train vs cross-validation vs test scores for every classifier (overfitting check).

Each model is refitted with exactly the configuration reported in the notebook (its CV-chosen imbalance option,
same seed and split) and scored on the training data it was fitted on and on the untouched test set.
Output: outputs/tables/train_vs_test.csv, outputs/tables/split_summary.csv, outputs/results/train_vs_test.json
Usage : python -m src.train_vs_test
"""
from __future__ import annotations

import pandas as pd

from . import classification as clf, evaluation as ev, preprocessing as pp, utils as U
from .data_loader import load_dataset

METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")


def main() -> None:
    U.set_seed()
    data = pp.arrange(pp.remove_duplicates(load_dataset())[0])
    X_train, X_test, y_train, y_test = pp.split(data, test_size=0.2)
    n = len(data)
    split = pd.DataFrame({
        "rows": [len(y_train), len(y_test), n],
        "share_pct": [len(y_train) / n * 100, len(y_test) / n * 100, 100.0],
        "legitimate": [int((y_train == 0).sum()), int((y_test == 0).sum()), int((data[U.TARGET] == 0).sum())],
        "fraud": [int(y_train.sum()), int(y_test.sum()), int(data[U.TARGET].sum())],
        "fraud_pct": [y_train.mean() * 100, y_test.mean() * 100, data[U.TARGET].mean() * 100]},
        index=["train", "test", "total (after removing duplicates)"]).round(4)
    U.save_table(split, "split_summary.csv")
    print(split)

    chosen = pd.read_csv(U.TABLE_DIR / "classification_comparison.csv", keep_default_na=False).set_index("model")["imbalance"]
    cv = pd.read_csv(U.TABLE_DIR / "classification_cv_pr_auc.csv", keep_default_na=False)
    pos_w = float((y_train == 0).sum() / (y_train == 1).sum())
    rows = []
    for name in clf.MODEL_NAMES:
        imb = chosen[name]
        pipe = clf.make_pipeline(name, imb, pos_weight=pos_w).fit(X_train, y_train)
        for part, X, y in (("train", X_train, y_train), ("test", X_test, y_test)):
            p = pipe.predict_proba(X)[:, 1]
            m = ev.binary_metrics(y, (p >= 0.5).astype(int), p)
            rows.append({"model": name, "imbalance": imb, "data": part, **{k: m[k] for k in METRICS}})
        c = cv[(cv.model == name) & (cv.imbalance == imb)].iloc[0]
        rows.append({"model": name, "imbalance": imb, "data": "5-fold CV (train)", "pr_auc": c.cv_pr_auc_mean})
        print(name, imb, "done")
    out = pd.DataFrame(rows)
    U.save_table(out, "train_vs_test.csv", index=False)
    U.save_json({"split": split.reset_index().to_dict(orient="records"), "scores": out.to_dict(orient="records")}, "train_vs_test.json")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
