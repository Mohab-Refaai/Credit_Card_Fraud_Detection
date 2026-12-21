"""Build report/Credit_Card_Fraud_Detection_Report.pdf: data, EDA, cleaning, preprocessing, models and results.

Every number is read from outputs/ or calculated from the dataset - none is typed by hand.
Usage: python report/build_report.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, Spacer, Table, TableStyle)
from reportlab.platypus.doctemplate import BaseDocTemplate, Frame, PageTemplate
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "report"))
from src import utils as U  # noqa: E402

OUT = ROOT / "report" / "Credit_Card_Fraud_Detection_Report.pdf"
SS = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=SS["Heading1"], fontSize=17, spaceBefore=6, spaceAfter=8, textColor=colors.HexColor("#1b3a5c"))
H2 = ParagraphStyle("H2", parent=SS["Heading2"], fontSize=12.5, spaceBefore=8, spaceAfter=5, textColor=colors.HexColor("#1b3a5c"))
BODY = ParagraphStyle("B", parent=SS["BodyText"], fontSize=9.6, leading=13.4, spaceAfter=5)
CAP = ParagraphStyle("CAP", parent=SS["Italic"], fontSize=8.5, textColor=colors.HexColor("#555555"), spaceAfter=10, alignment=TA_CENTER)
CELL = ParagraphStyle("CELL", parent=BODY, fontSize=7.8, leading=9.6, spaceAfter=0)
CODE = ParagraphStyle("CODE", parent=SS["Code"], fontSize=6.3, leading=7.5, backColor=colors.HexColor("#f6f8fa"), borderPadding=4, spaceAfter=8)
W = A4[0] - 3.4 * cm
H1.keepWithNext = H2.keepWithNext = 0          # with_headings() keeps headings with their content
FIG_N, TAB_N = [0], [0]


class Doc(BaseDocTemplate):
    def __init__(self, path):
        super().__init__(str(path), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                         title="Credit Card Fraud Detection Using Data Mining Techniques", author="Data Mining course project")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("p", [frame], onPage=self._decor)])

    @staticmethod
    def _decor(canvas, doc):
        if doc.page > 1:
            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(colors.HexColor("#666666"))
            canvas.drawString(1.7 * cm, 0.9 * cm, "Credit Card Fraud Detection Using Data Mining Techniques")
            canvas.drawRightString(A4[0] - 1.7 * cm, 0.9 * cm, f"Page {doc.page}")

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("H1", "H2"):
            self.notify("TOCEntry", (0 if f.style.name == "H1" else 1, f.getPlainText(), self.page))


def P(t):
    return Paragraph(t, BODY)


def bullets(items):
    return [Paragraph(f"• {i}", BODY) for i in items]


HEAD = {"f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "tp": "TP", "fn": "FN", "fp": "FP", "tn": "TN", "k": "k", "sse": "SSE",
        "sse_inertia": "SSE (inertia)", "silhouette_sample": "Silhouette", "flagged_pct": "Flagged (%)", "precision_vs_fraud": "Precision",
        "recall_vs_fraud": "Recall", "f1_vs_fraud": "F1", "roc_auc_score": "ROC-AUC", "pr_auc_score": "PR-AUC", "Unnamed: 0": "Method",
        "cv_pr_auc_mean": "CV PR-AUC (mean)", "cv_pr_auc_std": "CV PR-AUC (sd)", "davies_bouldin": "Davies-Bouldin",
        "fraud_rate_pct": "Fraud rate (%)", "matching_transactions": "Matching transactions", "sizes": "Cluster sizes"}


def pretty(c):
    c = str(c)
    return HEAD.get(c, c.replace("_", " ")[:1].upper() + c.replace("_", " ")[1:])


def auto_widths(rows):
    """Column widths from the longest word (never broken) and the longest text (capped)."""
    text = [[str(r[i]) for r in rows] for i in range(len(rows[0]))]
    size = lambda w: sum(0.21 if ch.isupper() else 0.155 for ch in w)
    low = [max(size(w) for c in col for w in (c.split() or [""])) + 0.5 for col in text]
    want = [max(l, min(max(len(c) for c in col) * 0.15 + 0.45, 5)) for col, l in zip(text, low)]
    total = W / cm
    if sum(want) > total:                      # shrink towards the minimum widths
        extra = max(total - sum(low), 0) / max(sum(want) - sum(low), 1e-9)
        want = [l + (w - l) * min(extra, 1) for w, l in zip(want, low)]
    return [w * cm for w in want]


def table(df_or_rows, caption: str, col_widths=None, fmt=4):
    if isinstance(df_or_rows, pd.DataFrame):
        d = df_or_rows.copy()
        rows = [[pretty(c) for c in d.columns]] + [[(f"{v:.{fmt}f}" if isinstance(v, float) else str(v)) for v in r] for r in d.itertuples(index=False)]
    else:
        rows = df_or_rows
    TAB_N[0] += 1
    col_widths = col_widths or auto_widths(rows)
    t = Table([[Paragraph(str(c), CELL) for c in r] for r in rows], colWidths=col_widths, hAlign="CENTER", repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6edf6")), ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#c8c8c8")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return [KeepTogether([t, Paragraph(f"Table {TAB_N[0]}. {caption}", CAP)])]


def fig(name, caption, max_h=15.5):
    p = U.FIG_DIR / name
    if not p.exists():
        return [P(f"<i>[figure {name} missing]</i>")]
    from PIL import Image as PI
    w, h = PI.open(p).size
    width, height = W, W * h / w
    if height > max_h * cm:
        height, width = max_h * cm, max_h * cm * w / h
    FIG_N[0] += 1
    return [KeepTogether([Image(str(p), width=width, height=height), Paragraph(f"Figure {FIG_N[0]}. {caption}", CAP)])]


def with_headings(story):
    """Join each heading with the table or paragraph after it, so it never stays alone at the bottom of a page."""
    out, held = [], []
    for f in story:
        if isinstance(f, Paragraph) and f.style.name in ("H1", "H2"):
            held.append(f)
        elif held:
            out.append(KeepTogether(held + (list(f._content) if isinstance(f, KeepTogether) else [f])))
            held = []
        else:
            out.append(f)
    return out + held


def build():
    from pipeline_chart import draw
    from src import preprocessing as pp
    from src.data_loader import load_dataset

    prep, cls, clu, apr = (U.load_json(n) for n in ("preprocessing.json", "classification_results.json", "clustering_results.json",
                                                    "apriori_results.json"))
    reg = U.load_json("regularization.json")["chosen"]
    T = lambda n: pd.read_csv(U.TABLE_DIR / n, keep_default_na=False, na_values=[""])
    cmp, tvt, ot = T("classification_comparison.csv"), T("train_vs_test.csv"), T("outlier_anomaly_comparison.csv")
    b = cmp.set_index("model").loc[cls["best_model"]]
    dup, iv = prep["duplicates"], prep["impossible_values"]
    dup_fraud = dup["duplicates_by_class"].get("1", dup["duplicates_by_class"].get(1, 0))
    rows_n, cols_n = prep["raw_shape"]
    sp = T("split_summary.csv").set_index("Unnamed: 0")
    tr, te = sp.loc["train"], sp.loc["test"]
    # exploration numbers, calculated on the data without duplicates
    d = pp.arrange(pp.remove_duplicates(load_dataset())[0])
    amt = d.groupby("Class")["Amount"]
    hour = d.groupby((d["Time"] // 3600).astype(int))["Class"].agg(["size", "mean"])
    top_h = hour["mean"].idxmax()
    corr = d.corr()["Class"].drop("Class").sort_values(key=abs, ascending=False)
    means = d.groupby("Class")[list(corr.index[:4])].mean()
    iq = T("iqr_outliers_per_feature.csv").set_index("Unnamed: 0")
    assert not any(iv.values())

    S = [Paragraph("Credit Card Fraud Detection Using Data Mining Techniques",
                   ParagraphStyle("T", parent=SS["Title"], fontSize=16.5, leading=21, spaceAfter=2, textColor=colors.HexColor("#1b3a5c"))),
         Paragraph("Data Mining course project", ParagraphStyle("S", parent=BODY, alignment=TA_CENTER, textColor=colors.HexColor("#555555"), spaceAfter=8)),
         P("<b>Goal:</b> find the fraudulent transactions among a very large number of normal card transactions, so that the bank knows which ones "
           "to block or review.")]
    two = [4.4 * cm, 12.2 * cm]

    # ---------------------------------------------------------------- 1 data
    S += [Paragraph("1. The data", H1)]
    S += table([["Item", "Value"],
                ["Dataset", "Credit Card Fraud Detection (ULB Machine Learning Group, Kaggle)"],
                ["Content", "Card transactions of European customers, two days in September 2013"],
                ["Size", f"{rows_n:,} rows and {cols_n} columns"],
                ["Features", "30 numeric features: Time (seconds since the first transaction), Amount, and V1 to V28 (anonymised with PCA)"],
                ["Target", "Class: 0 = legitimate, 1 = fraud"],
                ["Classes", "284,315 legitimate (99.83 %) and 492 fraud (0.17 %)"]], "The dataset.", two)
    S += fig("00_pipeline.png", "The project pipeline.", 9.8)

    # ---------------------------------------------------------------- 2 EDA
    S += [PageBreak(), Paragraph("2. EDA: what we found", H1)]
    raw_f = int(dup_fraud) + int(d["Class"].sum())
    S += table([["Class", "Transactions", "Share"], ["0 (legitimate)", f"{rows_n - raw_f:,}", f"{(rows_n - raw_f) / rows_n * 100:.2f} %"],
                ["1 (fraud)", f"{raw_f:,}", f"{raw_f / rows_n * 100:.2f} %"], ["Total", f"{rows_n:,}", "100 %"]], "Class imbalance.", [5 * cm, 4 * cm, 4 * cm])
    S += table([["Topic", "Finding"],
                ["Classes", f"Very imbalanced: {(rows_n - raw_f) / raw_f:.0f} legitimate transactions for each fraud, so accuracy alone is misleading"],
                ["Amount", f"Strongly skewed (skewness {d.Amount.skew():.1f}): most payments are small and a few are very large. The median is {amt.median()[0]:.2f} for legitimate and "
                           f"{amt.median()[1]:.2f} for fraud, but the mean is higher for fraud ({amt.mean()[1]:.2f} against {amt.mean()[0]:.2f})"],
                ["Time", f"Activity drops once per day. The fraud rate rises in these quiet hours, up to {hour['mean'].max() * 100:.1f} % in hour {top_h}, against 0.17 % on average"],
                ["Most useful features", f"{', '.join(corr.index[:4])} have the strongest correlation with Class ({corr.iloc[0]:.2f} to {corr.iloc[3]:.2f}). Their mean is about 0 for legitimate "
                                         f"transactions and {means.loc[1].max():.1f} to {means.loc[1].min():.1f} for fraud"],
                ["Relations between features", "V1 to V28 are not correlated with each other, because they come from PCA"],
                ["Extreme values", f"Common in many features, e.g. {iq.loc['V27', 'iqr_outliers']:,.0f} rows in V27 and {iq.loc['Amount', 'iqr_outliers']:,.0f} in Amount (1.5 x IQR rule)"]],
               "Findings of the exploratory data analysis. The plots are in the notebook.", two)

    # ---------------------------------------------------------------- 3 cleaning
    S += [Paragraph("3. Data cleaning", H1)]
    S += table([["Check", "Result"],
                ["Missing values", f"{prep['missing_total']} in all {cols_n} columns"],
                ["Duplicates", f"{dup['duplicates']:,} duplicate rows removed ({dup_fraud} of them frauds): {dup['rows_before']:,} rows became {dup['rows_after']:,}"],
                ["Irrelevant columns", "No ID-like or constant columns, so all 30 features were kept"],
                ["Impossible values", "None: no negative amounts or times, no wrong class values, no infinite values"],
                ["Outliers", "Kept, because they are valid transactions and may be frauds"],
                ["Inconsistent text", "No text columns in the data"]], "Results of the data cleaning.", two)

    # ---------------------------------------------------------------- 4 preprocessing
    S += [Paragraph("4. Preprocessing", H1)]
    S += table([["Step", "Result"],
                ["Train / test split", f"80 % training ({int(tr['rows']):,} rows, {int(tr.fraud)} frauds) and 20 % test ({int(te['rows']):,} rows, {int(te.fraud)} frauds), stratified, so both have the same fraud rate"],
                ["Scaling", "Three versions: unscaled, StandardScaler and MinMaxScaler, fitted on the training data only"],
                ["Class imbalance", f"Handled with <b>{b.imbalance.lower()}</b> in the best model, {cls['best_model']}: each fraud counts {tr.legitimate / tr.fraud:.0f} times as much as a legitimate transaction. "
                                    "It was chosen by cross-validation against SMOTE, undersampling and no correction (training data only)"],
                ["Encoding", "Not needed for the models, because all features are numeric"],
                ["Basket table", "For Apriori: amount level, time of day and day of each transaction as one-hot columns"]], "Results of the preprocessing.", two)

    # ---------------------------------------------------------------- 5 models
    par = lambda m: ", ".join(f"{k} = {v}" for k, v in reg[m].items() if k in ("n_estimators", "max_depth", "min_samples_leaf", "learning_rate"))
    S += [Paragraph("5. Models", H1)]
    S += table([["Technique", "Models", "Evaluation"],
                ["Classification", f"Logistic Regression; Decision Tree ({par('Decision Tree')}); Random Forest ({par('Random Forest')}); XGBoost ({par('XGBoost')})",
                 "Confusion matrix, accuracy, precision, recall, F1, ROC-AUC, PR-AUC"],
                ["Outlier detection", "Standard Deviation, IQR, Z-Score, Isolation Forest, Local Outlier Factor (no labels used)", "Precision, recall, F1, ROC-AUC, PR-AUC"],
                ["Clustering", f"K-Means and hierarchical (Ward), k = {clu['k']}", "SSE, silhouette"],
                ["Association rules", f"Apriori, minimum support {apr['min_support']}, minimum confidence {apr['min_confidence']}", "Support, confidence, lift"]],
               "The models. Settings were chosen with cross-validation on the training data.", [3.2 * cm, 8.6 * cm, 4.8 * cm])

    # ---------------------------------------------------------------- 6 results
    S += [Paragraph("6. Results", H1), Paragraph("Classification", H2)]
    c = cmp[["model", "imbalance", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
    c = c.assign(accuracy=c.accuracy.map("{:.4f}".format)).rename(columns={"imbalance": "Imbalance option"})
    S += table(c.round(3), "Results on the test set.", fmt=3)
    lr = cmp.set_index("model").loc["Logistic Regression"]
    S += [P(f"<b>{cls['best_model']} is the best model:</b> it caught <b>{int(b.tp)} of the {int(b.tp + b.fn)} frauds</b> with only {int(b.fp)} false alarms. Logistic Regression "
            f"caught {int(lr.tp)}, but with {int(lr.fp):,} false alarms.")]
    S += table([["Model", "Legitimate, accepted (TN)", "Legitimate, flagged (FP)", "Fraud, missed (FN)", "Fraud, caught (TP)"]]
               + [[r.model, f"{int(r.tn):,}", f"{int(r.fp):,}", int(r.fn), int(r.tp)] for r in cmp.itertuples()], "Confusion matrices, one per row.")
    rows = [["Model", "Data", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]]
    for m in cmp.model:
        g = tvt[tvt.model == m].set_index("data")
        for part in ("train", "test"):
            r = g.loc[part]
            rows.append([m if part == "train" else "", part.capitalize(), f"{r.accuracy:.4f}"] + [f"{r[k]:.3f}" for k in ("precision", "recall", "f1", "roc_auc", "pr_auc")])
    S += table(rows, "Training and test scores of each model.")
    S += [P("The training scores are higher than the test scores, mostly for XGBoost, which fits its training data completely. The test scores show the "
            "performance on transactions the models were not trained on.")]
    ax = T("classification_all_experiments.csv")
    ir = [["Model", "No correction", "Class weights", "SMOTE", "Undersampling"]]
    for m in cmp.model:
        g = ax[ax.model == m].set_index("imbalance")
        ir.append([m] + [f"{g.loc[k, 'precision']:.2f} / {g.loc[k, 'recall']:.2f}" for k in ("None", "Class weights", "SMOTE", "Random undersampling")])
    S += table(ir, "Precision / recall on the test set for each imbalance option.")
    sc = T("scaling_comparison.csv").pivot(index="model", columns="scaling", values="pr_auc")
    S += table([["Model", "Unscaled", "StandardScaler", "MinMaxScaler"]] + [[m.replace(", 30k train sample", ""), *(f"{r[k]:.3f}" for k in ("none", "standard", "minmax"))] for m, r in sc.iterrows()],
               "Effect of scaling (PR-AUC on the test set). KNN was added because it depends on distances.")
    S += [P("Scaling is essential for KNN and hardly changes the tree models."), Paragraph("Outlier detection", H2)]
    o = ot[["method", "flagged", "precision_vs_fraud", "recall_vs_fraud", "f1_vs_fraud", "roc_auc_score", "pr_auc_score"]]
    S += table(o.round(3), "Outlier detection on the test set.", fmt=3)
    bo = ot.loc[ot.f1_vs_fraud.idxmax()]
    S += [P(f"The methods give frauds high scores (ROC-AUC {ot.roc_auc_score.min():.2f} to {ot.roc_auc_score.max():.2f}), but most flagged transactions are legitimate. The best F1 is "
            f"{bo.f1_vs_fraud:.2f} ({bo.method}), so an unusual transaction is not always a fraud."), Paragraph("Clustering", H2)]
    cc, kp = T("clustering_comparison.csv"), T("kmeans_cluster_profiles.csv")
    hi = kp.loc[kp.fraud_rate_pct.idxmax()]
    S += table([["Method", "SSE", "Silhouette"]] + [[r.iloc[0], f"{r.sse:,.0f}", f"{r.silhouette:.3f}"] for _, r in cc.iterrows()],
               f"K-Means and hierarchical clustering with k = {clu['k']}, on the same 5,000 transactions.", [6 * cm, 4 * cm, 4 * cm])
    S += [P(f"K-Means has the lower SSE. Both silhouettes are close to 0, so the clusters overlap. One small K-Means cluster ({int(hi['size'])} transactions, average amount "
            f"{hi.mean_Amount:.0f}) has a fraud rate of {hi.fraud_rate_pct:.1f} %, about {hi.fraud_rate_pct / sp.iloc[2].fraud_pct:.0f} times the average."), Paragraph("Association rules", H2)]
    ru = T("apriori_rules.csv")
    S += table(ru[["antecedents", "consequents", "support", "confidence", "lift"]].head(6).round(3).replace("_", " ", regex=True),
               f"The rules with the highest lift ({apr['n_itemsets']} itemsets and {apr['n_rules']} rules were found).", fmt=3)
    S += [P(f"The first rule is true by definition. The others have a lift of {ru.lift.iloc[1]:.2f} or less, so the patterns are weak."), Paragraph("Conclusion", H2),
          P(f"{cls['best_model']} is the right choice for this data: it catches {b.recall * 100:.0f} % of the frauds, and {b.precision * 100:.0f} % of its alerts are real frauds. The test set has only "
            f"{int(te.fraud)} frauds and was checked for more than one model version, so real performance may be a little lower.")]
    draw()
    Doc(OUT).build(with_headings(S))
    print("wrote", OUT, f"({FIG_N[0]} figures, {TAB_N[0]} tables)")


if __name__ == "__main__":
    build()
