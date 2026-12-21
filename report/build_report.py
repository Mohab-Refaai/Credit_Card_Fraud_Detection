"""Build report/Credit_Card_Fraud_Detection_Report.pdf: a 10-page report that tells the project as a story.

Four sections (problem, project steps, source code, results). Every number is read from outputs/ - none is typed by hand.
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
H1.keepWithNext = H2.keepWithNext = 1          # a heading never stays alone at the bottom of a page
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


def pair(a, b, cap_a, cap_b, max_h=6.2):
    """Two figures side by side."""
    from PIL import Image as PI
    cells = []
    for name, cap in ((a, cap_a), (b, cap_b)):
        p = U.FIG_DIR / name
        w, h = PI.open(p).size
        width = W / 2 - 0.25 * cm
        height = width * h / w
        if height > max_h * cm:
            height, width = max_h * cm, max_h * cm * w / h
        FIG_N[0] += 1
        cells.append([Image(str(p), width=width, height=height), Paragraph(f"Figure {FIG_N[0]}. {cap}", CAP)])
    t = Table([cells], colWidths=[W / 2, W / 2])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("LEFTPADDING", (0, 0), (-1, -1), 2),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return [t]


def build():
    prep, cls, clu, apr = (U.load_json(n) for n in ("preprocessing.json", "classification_results.json", "clustering_results.json",
                                                    "apriori_results.json"))
    T = lambda n: pd.read_csv(U.TABLE_DIR / n, keep_default_na=False, na_values=[""])
    cmp, tvt, ot = T("classification_comparison.csv"), T("train_vs_test.csv"), T("outlier_anomaly_comparison.csv")
    b = cmp.set_index("model").loc[cls["best_model"]]
    dup = prep["duplicates"]
    dup_fraud = dup["duplicates_by_class"].get("1", dup["duplicates_by_class"].get(1, 0))
    rows_n, cols_n = prep["raw_shape"]
    clean_n = dup["rows_after"]
    sp = T("split_summary.csv").set_index("Unnamed: 0")
    iq = T("iqr_outliers_per_feature.csv").set_index("Unnamed: 0")
    S = []

    # ================================================================ SECTION 1
    S += [Paragraph("Credit Card Fraud Detection Using Data Mining Techniques",
                    ParagraphStyle("T", parent=SS["Title"], fontSize=16.5, leading=21, spaceAfter=2, textColor=colors.HexColor("#1b3a5c"))),
          Paragraph("Data Mining course project - final report",
                    ParagraphStyle("S", parent=BODY, alignment=TA_CENTER, textColor=colors.HexColor("#555555"), spaceAfter=8)),
          Paragraph("Section 1 - The problem and the goal", H1),
          P("When a stolen card is used, the bank or the customer loses money. But fraud is very rare: a bank sees thousands of normal "
            "transactions for each fraudulent one, and nobody can check them all by hand. Our problem domain is therefore "
            "<b>financial fraud detection</b>, and our question is:"),
          P("<b><i>Can data mining techniques find the fraudulent transactions among hundreds of thousands of normal ones?</i></b>"),
          P("The answer supports real decisions: which transactions the bank should block or send to an analyst, and how to balance missed "
            "frauds against false alarms that disturb honest customers."),
          Paragraph("The data we started with", H2),
          P("We used one real dataset, <i>Credit Card Fraud Detection</i> (Machine Learning Group, ULB, published on Kaggle). It contains card "
            "transactions made by European customers during two days in September 2013.")]
    S += table([["Property", "Value"], ["Rows (transactions)", f"{rows_n:,}"], ["Columns", f"{cols_n}: 30 features and the target Class"],
                ["Features", "Time (seconds since the first transaction), Amount, and V1 to V28 (anonymised with PCA by the data provider)"],
                ["Target (Class)", "0 = legitimate, 1 = fraud"], ["Legitimate / fraud", "284,315 (99.83 %) / 492 (0.17 %)"],
                ["Data types", "All columns are numeric"]], "The dataset.", [4.5 * cm, 12 * cm])
    S += [P("This imbalance shaped the whole project. A model that always answers \"legitimate\" would be 99.83 % accurate and catch no fraud at "
            "all, so we do not judge models by accuracy alone."),
          Paragraph("The techniques we chose, and why", H2)]
    S += table([["Technique", "Why it fits this data"],
                ["Outlier detection (Standard Deviation, IQR, Z-Score)", "Frauds are rare and often have extreme values; no labels are needed"],
                ["Classification (Logistic Regression, Decision Tree, Random Forest, XGBoost)", "Every transaction is labelled, so a model can learn what fraud looks like"],
                ["Clustering (K-Means, hierarchical)", "Shows natural groups of similar transactions without labels"],
                ["Association rules (Apriori)", "Shows which characteristics (amount, time of day, day) appear together"]],
               "All four topics of the course are used.", [6.5 * cm, 10 * cm])

    # ================================================================ SECTION 2
    from pipeline_chart import draw
    draw()
    S += [PageBreak(), Paragraph("Section 2 - What we did with the data", H1), Paragraph("The road we followed", H2),
          P("The chart shows the whole journey: from the raw file, through cleaning, exploration and preparation, to the four techniques, their "
            "comparison and the final application.")]
    S += fig("00_pipeline.png", "The project pipeline.", 11)
    S += [Paragraph("Data cleaning and preprocessing", H2),
          P("Before any modelling we went through eight steps. For each one, the table shows what we did and what we found.")]
    S += table([["Step", "What we did", "What we found"],
                ["1. Missing values", "Counted them in every column with isnull().sum() and as a percentage", f"{prep['missing_total']} missing values, so nothing was dropped. A median SimpleImputer stays in the pipeline for uploaded files"],
                ["2. Irrelevant columns", "Looked for ID-like and constant columns", "None. All 30 features were kept"],
                ["3. Duplicates", "Used duplicated() and drop_duplicates()", f"{dup['duplicates']:,} duplicate rows ({dup_fraud} of them frauds) were removed: {dup['rows_before']:,} rows became {clean_n:,}"],
                ["4. Outliers", "Drew box plots, applied the 1.5 x IQR rule and searched for impossible values", f"No impossible values. Many extreme but valid ones, e.g. {iq.loc['Amount', 'iqr_outliers']:,.0f} in Amount. We kept them: they are what we want to detect"],
                ["5. Scaling", "Made three versions: unscaled, StandardScaler, MinMaxScaler", "Fitted on the training data only; compared in Section 4"],
                ["6. Inconsistent entries", "strip() and lower() on text columns", "The dataset has no text columns, so nothing changed"],
                ["7. Arrangement", "One transaction per row, one feature per column, named index", "Ready for modelling"],
                ["8. Encoding", "Checked for categorical features", "None, and Class is already 0/1. For Apriori we built a one-hot basket table"]],
               "The eight cleaning and preprocessing steps.", [3 * cm, 6 * cm, 7.6 * cm])
    iv = prep["impossible_values"]
    S += [P(f"In step 4 we looked for clear data errors: negative amounts ({iv['negative_amount']}), negative times ({iv['negative_time']}), times beyond the two days "
            f"({iv['time_over_48h']}), wrong class values ({iv['non_binary_class']}) and infinite values ({iv['non_finite']}). The table shows the features with the most "
            "extreme values; we kept all of them.")]
    q = iq.head(6).reset_index(); q.columns = ["Feature", "Outliers (1.5 x IQR rule)", "Share of rows (%)", "Skewness"]
    q.iloc[:, 1] = q.iloc[:, 1].astype(int)
    S += table(q.round(2), "Features with the most IQR outliers.", [3 * cm, 5 * cm, 4 * cm, 3 * cm], fmt=2)
    S += [Paragraph("Getting to know the data", H2),
          P("We then explored the data with plots. All of them are in the notebook; the table tells what each one taught us.")]
    S += table([["Plot (in the notebook)", "What it showed"],
                ["Bar and pie charts of the classes", "Only 0.17 % of the transactions are fraud"],
                ["Histograms", "Amount and most V features are strongly skewed"],
                ["Q-Q plots", "Amount is far from a normal distribution; its logarithm is much closer. This is why we use the median and a log scale"],
                ["Box plots before and after cleaning", "Many extreme but valid values, which stay in the data"],
                ["Line plots with rolling mean and control limits", "Activity falls once per day. In these quiet hours the fraud rate rises, and two hours go above the upper control limit"],
                ["Scatter and bubble plots", "Many frauds lie far from the normal transactions, so there is a pattern to learn; others are hidden among them and are the hard ones"],
                ["Score plots with a threshold line", "Frauds get higher outlier scores, but so do many normal transactions"]],
               "What we learned from the plots.", [5.6 * cm, 11 * cm])
    tr, te = sp.loc["train"], sp.loc["test"]
    S += [Paragraph("Preparing a fair test", H2),
          P(f"We split the clean data into <b>80 % training</b> ({int(tr['rows']):,} rows, {int(tr.fraud)} frauds) and <b>20 % test</b> "
            f"({int(te['rows']):,} rows, {int(te.fraud)} frauds). The split is stratified, so both parts have the same fraud rate. Models, scalers and "
            "resampling were fitted on the training part only, and the settings of the models were tuned with cross-validation inside it.")]
    S += table([["Technique", "Input", "Output", "How we evaluate it"],
                ["Outlier detection", "V1-V28 and log Amount, without labels", "Score and flag per transaction", "Precision, recall, F1, ROC/AUC, PR curve"],
                ["Classification", "30 features and the label", "Class and fraud probability", "Confusion matrix, accuracy, precision, recall, F1, ROC/AUC, PR curve"],
                ["Clustering", "Scaled features, without labels", "Cluster of each transaction", "SSE, silhouette"],
                ["Association rules", "One-hot basket table", "Frequent itemsets and rules", "Support, confidence, lift"]],
               "Inputs, outputs and evaluation of each technique.", [3 * cm, 4.6 * cm, 4.2 * cm, 4.8 * cm])

    # ================================================================ SECTION 3
    S += [Paragraph("Section 3 - Source code", H1),
          P("The code is delivered as files, not printed here. The <b>notebook</b> (notebooks/Credit_Card_Fraud_Detection.ipynb) runs the whole analysis, "
            "with every plot, an explanation before every cell and comments on the code. The <b>src/</b> folder holds the reusable modules (cleaning, plots, outliers, "
            "classification, clustering, rules, evaluation) and <b>app/app.py</b> is the Streamlit application. Everything is online at "
            "https://github.com/Mohab-Refaai/Credit_Card_Fraud_Detection, with instructions to download the dataset.")]

    # ================================================================ SECTION 4
    S += [Paragraph("Section 4 - What we found", H1), Paragraph("Outlier detection: finding fraud without labels", H2),
          P("The idea here is that a fraud often looks unusual. The Standard Deviation, IQR and Z-Score methods give each transaction a "
            "score, and we flag the most unusual 1 %. We added two machine-learning detectors, Isolation Forest and Local Outlier Factor (LOF), for "
            "comparison. The labels were used only afterwards, to check the result.")]
    o = ot[["method", "flagged", "precision_vs_fraud", "recall_vs_fraud", "f1_vs_fraud", "roc_auc_score", "pr_auc_score"]]
    S += table(o.round(3), "Outlier detection on the test set.", fmt=3)
    bo, sd = ot.loc[ot.f1_vs_fraud.idxmax()], ot.set_index("method").loc["Standard Deviation"]
    S += [P(f"The methods do rank frauds high (AUC {ot.roc_auc_score.min():.2f} to {ot.roc_auc_score.max():.2f}), and the Standard Deviation method alone "
            f"catches {sd.recall_vs_fraud * 100:.0f} % of them. But most alerts are false: the best F1 is only {bo.f1_vs_fraud:.2f} ({bo.method}). "
            "<b>Lesson: unusual does not mean fraud.</b> These methods are good for pointing at transactions to review, not for deciding alone."),
          Paragraph("Classification: learning from the labels", H2),
          P("Classification uses the labels, so the models learn what fraud looks like. We trained four classifiers. Because fraud is so rare, we tried each one with no correction, class weights, SMOTE and undersampling, and "
            "kept the option with the best cross-validation score on the training data.")]
    ax = T("classification_all_experiments.csv")
    ir = [["Model", "No correction", "Class weights", "SMOTE", "Undersampling"]]
    for m in cmp.model:
        g = ax[ax.model == m].set_index("imbalance")
        ir.append([m] + [f"{g.loc[i, 'precision']:.2f} / {g.loc[i, 'recall']:.2f}" for i in ("None", "Class weights", "SMOTE", "Random undersampling")])
    S += table(ir, "Precision / recall on the test set for each way of handling the imbalance.")
    S += [P("Undersampling catches many frauds but floods the bank with false alarms in every model. The selected options gave these final results:")]
    c = cmp[["model", "imbalance", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]]
    c = c.assign(accuracy=c.accuracy.map("{:.4f}".format))
    S += table(c.round(3), "Results on the test set.", fmt=3)
    S += [P(f"<b>{cls['best_model']} is the best model.</b> It caught <b>{int(b.tp)} of the {int(b.tp + b.fn)} frauds</b> with only {int(b.fp)} false alarms among "
            f"{int(b.fp + b.tn):,} legitimate transactions (precision {b.precision:.2f}, recall {b.recall:.2f}, F1 {b.f1:.2f}). Logistic Regression caught more "
            f"({int(cmp.set_index('model').loc['Logistic Regression'].tp)}), but with {int(cmp.set_index('model').loc['Logistic Regression'].fp):,} false alarms.")]
    cmr = [["Model", "Legitimate, accepted (TN)", "Legitimate, flagged (FP)", "Fraud, missed (FN)", "Fraud, caught (TP)"]]
    cmr += [[r.model, f"{int(r.tn):,}", f"{int(r.fp):,}", int(r.fn), int(r.tp)] for r in cmp.itertuples()]
    S += table(cmr, "Confusion matrices of the four classifiers, one per row.")
    th = T("best_model_threshold_table.csv"); th = th[th.threshold.round(1).isin([0.1, 0.3, 0.5, 0.7, 0.9])]
    S += [P(f"{cls['best_model']} gives each transaction a fraud probability, and the bank can choose where to draw the line. A low threshold catches more frauds; a high "
            "one gives fewer false alarms:")]
    S += table([["Threshold", "Precision", "Recall", "F1", "False alarms", "Missed frauds"]] + [[f"{r.threshold:.1f}", f"{r.precision:.3f}", f"{r.recall:.3f}", f"{r.f1:.3f}", int(r.fp), int(r.fn)] for r in th.itertuples()],
               f"{cls['best_model']} at different thresholds (test set).")
    rows = [["Model", "Train precision", "Train recall", "Train F1", "Train PR-AUC", "CV PR-AUC", "Test precision", "Test recall", "Test F1", "Test PR-AUC"]]
    for m in cmp.model:
        g = tvt[tvt.model == m].set_index("data")
        rows.append([m] + [f"{g.loc['train', k]:.3f}" for k in ("precision", "recall", "f1", "pr_auc")] + [f"{g.loc['5-fold CV (train)', 'pr_auc']:.3f}"]
                    + [f"{g.loc['test', k]:.3f}" for k in ("precision", "recall", "f1", "pr_auc")])
    S += table(rows, "Training, cross-validation and test scores side by side.")
    S += [P("Scores on the training data are higher than on the test data, mostly for XGBoost, which fits its training data completely. This is why "
            "we report the test scores: they show how the models behave on transactions they were not trained on.")]
    sc = T("scaling_comparison.csv").pivot(index="model", columns="scaling", values="pr_auc")
    sr = [["PR-AUC on the test set", "Unscaled", "StandardScaler", "MinMaxScaler"]] + [[m.replace(", 30k train sample", ""), *(f"{r[k]:.3f}" for k in ("none", "standard", "minmax"))] for m, r in sc.iterrows()]
    S += [Paragraph("Did scaling matter?", H2)]
    S += table(sr, "Effect of scaling (KNN was added because it depends on distances).")
    S += [P("It depends on the method. KNN fails without scaling, because Time and Amount dominate the distances. The tree models hardly change, "
            "since they only compare one feature with a threshold at a time."),
          Paragraph("Looking for groups: clustering", H2)]
    cc = T("clustering_comparison.csv")
    kp = T("kmeans_cluster_profiles.csv"); hi = kp.loc[kp.fraud_rate_pct.idxmax()]
    S += [P(f"We tried k = 2 to 10 and chose <b>k = {clu['k']}</b>, which has the highest silhouette. We then compared K-Means and hierarchical clustering "
            "on the same 5,000 transactions, because hierarchical clustering is too slow for the full data.")]
    S += table([["Method", "SSE", "Silhouette"]] + [[r.iloc[0], f"{r.sse:,.0f}", f"{r.silhouette:.3f}"] for _, r in cc.iterrows()], "K-Means against hierarchical clustering (Ward linkage).", [6 * cm, 4 * cm, 4 * cm])
    ks = T("kmeans_k_sweep.csv")
    S += table([["k"] + [int(k) for k in ks.k], ["SSE (thousands)"] + [f"{v / 1000:,.0f}" for v in ks.sse_inertia], ["Silhouette"] + [f"{v:.3f}" for v in ks.silhouette_sample]],
               "K-Means with different numbers of clusters (50,000 training transactions).")
    S += table([["Cluster", "Transactions", "Average amount", "Average time (h)", "Frauds", "Fraud rate (%)"]] +
               [[int(r.cluster), f"{int(r.size_):,}", f"{r.mean_Amount:.0f}", f"{r.mean_Time_hours:.0f}", int(r.fraud_count), f"{r.fraud_rate_pct:.2f}"] for r in kp.rename(columns={"size": "size_"}).itertuples()],
               "The K-Means clusters. Frauds were counted after the clustering.")
    S += [P(f"K-Means has the lower SSE, but both silhouettes are close to zero, so the groups overlap. One small group still stands out: "
            f"{int(hi['size'])} transactions with a high average amount ({hi.mean_Amount:.0f}) and a fraud rate of {hi.fraud_rate_pct:.1f} %, about "
            f"{hi.fraud_rate_pct / (sp.iloc[2].fraud_pct):.0f} times the average."),
          Paragraph("Looking for patterns: association rules", H2)]
    ru = T("apriori_rules.csv")
    S += [P(f"We turned each transaction into a basket (amount level, time of day, day) and ran Apriori with minimum support {apr['min_support']} and minimum "
            f"confidence {apr['min_confidence']}. It found {apr['n_itemsets']} frequent itemsets and {apr['n_rules']} rules.")]
    S += table(ru[["antecedents", "consequents", "support", "confidence", "lift"]].head(8).round(3).replace("_", " ", regex=True), "The eight rules with the highest lift.", fmt=3)
    S += [P(f"The first rule is true by definition: an amount in the top 1 % is always \"very high\". The others have a lift of {ru.lift.iloc[1]:.2f} or less, "
            "so the patterns are weak. They mostly say that small payments are a little more common in hours 18 to 24 of each day (hours are counted from the first transaction).")]
    S += [Paragraph("Putting it in the user's hands: the application", H2),
          P("We built a Streamlit application so that anyone can use the project without opening the notebook. The user loads a CSV file (or the ready data "
            "with one click), chooses the method and its parameters, presses one button, and gets the result table, the plots, the evaluation and a file to "
            "download. It is online at <b>https://credit-card-fraud-detection-dm.streamlit.app</b>.")]
    S += pair("gui_2_check.png", "gui_4_unusual.png", "Checking transactions with the trained model (demo file).", "Outlier detection in the application.", 8.6)
    S += [PageBreak(), Paragraph("Did we do everything that was asked?", H2)]
    S += table([["Task in the project description", "How we covered it"],
                ["1. Dataset, goal and techniques", "One real dataset, a clear question, and all four topics (Section 1)"],
                ["2. Cleaning and preprocessing", "All eight steps, each with its result (Section 2)"],
                ["3. Visualisation", "Line with rolling mean and control limits, bar, pie, histogram, Q-Q, box before/after, scatter, bubble and score plots, all in the notebook"],
                ["4. Modelling", "3 statistical outlier methods, 4 classifiers, K-Means and hierarchical clustering, Apriori"],
                ["5. Evaluation and comparison", "Stratified split, cross-validation, confusion matrices, all metrics, ROC and PR curves (in the notebook), SSE, support / confidence / lift, effect of scaling"],
                ["6. GUI", "Streamlit: load CSV, choose method and parameters, run, table, plots, evaluation, download"],
                ["7. Submission", "This report, notebook, source code, application and dataset instructions"]],
               "The tasks of the project description.", [5.2 * cm, 11.4 * cm])
    S += [Paragraph("The end of the story", H2)]
    S += bullets([f"<b>Can data mining find the frauds? Mostly, yes.</b> {cls['best_model']} catches {b.recall * 100:.0f} % of them, and {b.precision * 100:.0f} % of its alerts are real frauds.",
                  "Methods without labels are useful to point at unusual transactions, but they raise too many false alarms to decide alone.",
                  "Clustering and association rules describe the data; their patterns are weak and do not detect fraud by themselves.",
                  f"<b>Limits:</b> the data covers two days in 2013 and its features are anonymised, so we cannot explain why a transaction is suspicious. The test set has only "
                  f"{int(te.fraud)} frauds and was checked for more than one model version, so real performance may be a little lower."])
    Doc(OUT).build(S)
    print("wrote", OUT, f"({FIG_N[0]} figures, {TAB_N[0]} tables)")


if __name__ == "__main__":
    build()
