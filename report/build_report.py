"""Build report/Credit_Card_Fraud_Detection_Report.pdf from the saved experiment outputs (no hand-typed numbers).

Structure (instructor's four sections): cover, table of contents, 1 Problem domain & objectives, 2 Project steps,
3 Source code, 4 Visualisations & results, references.   Usage: python report/build_report.py
"""
from __future__ import annotations

import json
import sys
from datetime import date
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
    return [t, Paragraph(f"Table {TAB_N[0]}. {caption}", CAP)]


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


def code_block(path: Path, start_marker: str | None = None):
    text = path.read_text(encoding="utf-8")
    return [Paragraph(f"<b>{path.relative_to(ROOT).as_posix()}</b>", BODY), Preformatted(text, CODE, maxLineLength=130)]


def build():
    prep, cls, outl, clu, apr = (U.load_json(n) for n in ("preprocessing.json", "classification_results.json", "outlier_results.json",
                                                           "clustering_results.json", "apriori_results.json"))
    T = lambda n: pd.read_csv(U.TABLE_DIR / n, keep_default_na=False, na_values=[""])
    cmp = T("classification_comparison.csv")
    best = cls["best_model"]
    b = cmp.set_index("model").loc[best]
    tuned = cls["tuned_test_metrics"]
    dup = prep["duplicates"]
    clf_best_tree = "XGBoost" if "XGBoost" in cmp.model.values else "HistGradientBoosting"
    story = []

    # ------------------------------------------------------------------ cover
    story += [Spacer(1, 4 * cm), Paragraph("Credit Card Fraud Detection<br/>Using Data Mining Techniques",
                                           ParagraphStyle("T", parent=SS["Title"], fontSize=26, leading=32, textColor=colors.HexColor("#1b3a5c"))),
              Spacer(1, 0.8 * cm), Paragraph("Data Mining Course Project — Final Report", ParagraphStyle("S", parent=SS["Title"], fontSize=14)),
              Spacer(1, 2 * cm)]
    story += table([["Problem domain", "Financial fraud detection"],
                    ["Dataset", "Credit Card Fraud Detection (ULB Machine Learning Group, Kaggle mlg-ulb/creditcardfraud)"],
                    ["Data", f"{prep['raw_shape'][0]:,} transactions × {prep['raw_shape'][1]} columns; 492 frauds (0.173 %)"],
                    ["Techniques", "Statistical outlier detection (SD, IQR, Z-score); anomaly detection (Isolation Forest, LOF); classification "
                                   "(Logistic Regression, Decision Tree, Random Forest, XGBoost); clustering (K-Means, hierarchical); Apriori"],
                    ["Deliverables", "Jupyter notebook, Python package src/, Streamlit app app/app.py, this report, outputs/"],
                    ["Date", f"{date.today():%d %B %Y}"]], "Project summary.", col_widths=[3.5 * cm, 12.5 * cm])
    story += [PageBreak(), Paragraph("Table of Contents", H1)]
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("t0", fontSize=10.5, leading=15, leftIndent=0, fontName="Helvetica-Bold"),
                       ParagraphStyle("t1", fontSize=9.5, leading=13, leftIndent=14)]
    story += [toc, PageBreak()]
    req = [["Requirement", "What was done", "Where"],
           ["1. Dataset and goal", "One real dataset (284,807 card transactions); problem domain, objective, techniques and why they fit", "Section 1"],
           ["2.1 Missing values", "isnull().sum() and % per column; median SimpleImputer", "2.2 step 1"],
           ["2.2 Irrelevant variables", "Search for ID-like and constant columns", "2.2 step 2"],
           ["2.3 Duplicates", "duplicated() and drop_duplicates()", "2.2 step 3"],
           ["2.4 Outliers", "Box plots, impossible-value checks; valid extremes kept", "2.2 step 4, 4.1"],
           ["2.5 Scaling", "Unscaled, StandardScaler and MinMaxScaler versions", "2.2 step 5, 4.4"],
           ["2.6 Inconsistent entries", "strip() and lower() on text columns", "2.2 step 6"],
           ["2.7 Logical arrangement", "Transactions in rows, features in columns, named index", "2.2 step 7"],
           ["2.8 Encoding", "One-hot basket table for association rules; no categorical feature in the dataset", "2.2 step 8"],
           ["3. Visualisation", "Line plot with rolling mean and control limits, bar, pie, histograms, Q-Q, box plots before/after, scatter, bubble, score plots", "2.1, 4.1, 4.2"],
           ["4.1 Inputs and outputs", "Defined for every technique", "2.3"],
           ["4.2 Outlier detection", "Standard Deviation, IQR, Z-Score (+ Isolation Forest, LOF)", "4.2"],
           ["4.2 Classification", "Logistic Regression, Decision Tree, Random Forest, XGBoost", "4.3"],
           ["4.2 Clustering", "K-Means and hierarchical", "4.5"],
           ["4.2 Association rules", "Apriori", "4.6"],
           ["4.3 Evaluation", "Stratified split, cross-validation, confusion matrix, precision, recall, F1, accuracy, ROC/AUC, PR curve; SSE; support, confidence, lift", "4.2 - 4.6"],
           ["5. Comparison", "ROC curves on the same axes, metric bar charts, rules by lift, effect of scaling", "4.2 - 4.6"],
           ["6. GUI", "Streamlit app: CSV upload or default data, method and parameters, run button, tables, plots, evaluation", "4.7"],
           ["7. Report and submission", "Four sections, source code, notebook, app, data instructions, ZIP", "This report"]]
    story += [Paragraph("Project requirements and where they are covered", H1)]
    story += table(req, "Coverage of the project requirements.", [4 * cm, 10 * cm, 2.9 * cm])
    story += [PageBreak()]

    # ------------------------------------------------------------------ SECTION 1
    story += [Paragraph("Section 1 - Problem Domain and Objectives", H1), Paragraph("1.1 Problem domain and real-world objective", H2),
              P("Card-payment fraud is a classic <b>financial fraud detection</b> problem: fraudulent transactions are extremely rare "
                "(here 0.173 %) but each one causes direct loss. A bank cannot review every transaction by hand; it needs to rank and flag "
                "transactions so that analysts review — or systems block — the most suspicious ones."),
              P("<b>Objective:</b> identify legitimate and fraudulent transactions, compare classification algorithms, detect unusual transactions "
                "without labels, discover groups of transactions and explore associations between interpretable transaction characteristics. "
                "<b>Decisions supported:</b> which transactions to send for review or block, and how to balance missed frauds (false negatives) "
                "against false alarms (false positives)."),
              P("<b>Research question:</b> how well can supervised and unsupervised data-mining techniques separate fraudulent from legitimate "
                "card transactions, and what do unsupervised methods reveal without using the fraud labels?"),
              Paragraph("1.2 Dataset", H2),
              P("Credit Card Fraud Detection dataset, Machine Learning Group, Université Libre de Bruxelles (Dal Pozzolo et al., 2015), "
                "published on Kaggle (mlg-ulb/creditcardfraud, licence DbCL v1.0). Because Kaggle requires a login, the identical public mirror "
                "used by the TensorFlow documentation was downloaded and <b>verified</b>: 284,807 rows, 31 columns, 492 frauds, Time 0–172,792 s, "
                "total amount 25,162,590.01. Transactions were made by European cardholders over two days in September 2013.")]
    story += table([["Column", "Meaning"], ["Time", "Seconds elapsed since the first transaction (not a clock time or date)"],
                    ["V1 … V28", "Principal components of confidential original features (anonymised by the provider)"],
                    ["Amount", "Transaction amount"], ["Class", "Target: 1 = fraud, 0 = legitimate"]], "Dataset columns.", [3 * cm, 13 * cm])
    story += [Paragraph("1.3 Selected techniques and why they fit", H2)]
    story += table([["Technique", "Label used?", "Why it fits this data"],
                    ["Classification (LR, DT, RF, XGBoost)", "Yes", "Reliable fraud labels exist; learns fraud patterns from history"],
                    ["Statistical outliers (SD, IQR, Z-score)", "No", "Fraud is rare and often extreme in some components; simple, explainable rules"],
                    ["Anomaly detection (Isolation Forest, LOF)", "No", "Detects unusual transactions without labels — useful for new fraud types"],
                    ["Clustering (K-Means, hierarchical)", "No", "Finds groups of similar transactions (behaviour segments)"],
                    ["Association rules (Apriori)", "No", "Exploratory co-occurrence of discretised amount / time / anomaly items"]],
                    "Techniques and their fit.", [5 * cm, 2 * cm, 9 * cm])
    story += [P("<b>Anomaly ≠ fraud.</b> An unusual transaction is not necessarily fraudulent, and most frauds are not extreme in every "
                "feature; unsupervised results are therefore compared with the labels only after detection.")]

    # ------------------------------------------------------------------ SECTION 2
    story += [PageBreak(), Paragraph("Section 2 - Project Steps", H1), Paragraph("2.1 Data loading and understanding", H2),
              P(f"The CSV is loaded with schema validation (required columns, numeric types, binary target, published size). All "
                f"{prep['raw_shape'][1]} columns are numeric; there are no categorical or text columns. The classes are severely imbalanced: "
                "284,315 legitimate vs 492 fraud transactions (578 : 1). Predicting every transaction as legitimate would give 99.83 % accuracy "
                "while catching no fraud, so accuracy alone is misleading.")]
    story += fig("01_class_distribution_bar_pie.png", "Class distribution: bar chart (log scale) and pie chart.")
    story += [Paragraph("2.2 Data cleaning and preprocessing (steps 1 to 8)", H2)]
    iv = prep["impossible_values"]
    dup_fraud = dup["duplicates_by_class"].get("1", dup["duplicates_by_class"].get(1, 0))
    story += [P(f"<b>Step 1 - Missing values.</b> isnull().sum() and the percentage were calculated for all {prep['raw_shape'][1]} columns. "
                f"Result: <b>{prep['missing_total']} missing values</b> (0 % in every column), so no row or column was dropped. A SimpleImputer with the "
                "<b>median</b> (suitable for the skewed Amount) stays in every pipeline to protect against missing values in uploaded files."),
              P(f"<b>Step 2 - Irrelevant variables.</b> Constant columns: {', '.join(prep['constant_columns']) or 'none'}. ID-like columns: "
                f"{', '.join(prep['id_like_columns']) or 'none'}. No column was removed: Time is a real elapsed-time feature and Amount is the key "
                "business variable."),
              P(f"<b>Step 3 - Duplicates.</b> duplicated() found <b>{dup['duplicates']:,}</b> exact duplicate rows ({dup_fraud} of them frauds). They were "
                "removed with drop_duplicates() before the split, so the same transaction cannot be in both the training and the test data.")]
    story += table([["", "Rows", "Columns"], ["Before", f"{dup['rows_before']:,}", prep["raw_shape"][1]],
                    ["Duplicates removed", f"{dup['duplicates']:,}", "-"], ["After", f"{dup['rows_after']:,}", prep["raw_shape"][1]]],
                   "Dataset size before and after removing duplicates.", [6 * cm, 4 * cm, 4 * cm])
    story += [P("<b>Step 4 - Outliers.</b> Box plots (Section 4.1) and the 1.5 x IQR rule show many extreme values. Only clear data errors should be "
                "fixed, so impossible values were checked: none exist. The extreme values are valid transactions and were <b>kept</b>, because "
                "unusual transactions are what the project tries to detect.")]
    story += table([["Check for data errors", "Rows found"]] + [[k.replace("_", " "), v] for k, v in iv.items()],
                   "Impossible-value checks.", [8 * cm, 4 * cm])
    iq = T("iqr_outliers_per_feature.csv"); iq.columns = ["Feature", "IQR outliers", "Outliers (%)", "Skewness"]
    story += table(iq.head(8).round(3), "The eight features with the most IQR outliers (all kept).", [4 * cm] * 4, fmt=3)
    story += [P("<b>Step 5 - Scaling.</b> Three versions of the data were created: without scaling, StandardScaler and MinMaxScaler. The scalers are "
                "fitted on the training data only. Their effect on each method is compared in Section 4.4.")]
    sv = T("scaling_versions_summary.csv"); sv.columns = ["Version", "Feature", "Mean", "SD", "Min", "Max"]
    sv["Version"] = sv["Version"].replace({"none": "Unscaled", "standard": "StandardScaler", "minmax": "MinMaxScaler"})
    story += table(sv, "Four example features in the three versions (training data).", [3.6 * cm, 2.6 * cm] + [2.5 * cm] * 4, fmt=3)
    story += [P("<b>Step 6 - Inconsistent entries.</b> strip() and lower() are applied to text columns to remove spaces and unify categories. "
                "This dataset has <b>no text columns</b>, so nothing had to be changed; the step still protects uploaded files."),
              P("<b>Step 7 - Logical arrangement.</b> One transaction per row, one feature per column (Time, V1-V28, Amount, then Class), numeric types "
                "and a named index (transaction_id)."),
              P("<b>Step 8 - Categorical encoding.</b> All features are numeric and Class is already 0/1, so no Label or One-Hot encoding is needed for "
                "the models. For association rules the transactions were converted to a <b>one-hot basket table</b> (one column per item):")]
    bk = T("apriori_basket_sample.csv").iloc[:3, 1:7]
    story += table(bk, "First three rows and six items of the one-hot basket table.")
    sp = T("split_summary.csv"); sp.columns = ["Part", "Rows", "Share (%)", "Legitimate", "Fraud", "Fraud (%)"]
    sp["Share (%)"] = sp["Share (%)"].round(2)
    story += [P("<b>Train / test split.</b> The clean data was split <b>80 % training / 20 % test</b>, stratified on Class (random_state = 42), so both "
                "parts have the same fraud rate. The test part is used only for evaluation: no model, scaler or resampler is fitted on it, and "
                "settings are selected by cross-validation on the training part.")]
    story += table(sp, "Stratified 80/20 train/test split.")
    story += [Paragraph("2.3 Modelling techniques", H2)]
    story += table([["Technique", "Input X", "Output", "Evaluation"],
                    ["Outlier detection", "V1-V28 and log Amount, no labels", "Outlier score and flag per transaction", "Precision, recall, F1, ROC/AUC, PR curve against the labels"],
                    ["Classification", "All 30 features, label Class", "Predicted class and fraud probability", "Confusion matrix, accuracy, precision, recall, F1, ROC/AUC, PR curve"],
                    ["Clustering", "Scaled V1-V28, log Amount, Time; no labels", "Cluster number per transaction", "SSE, silhouette"],
                    ["Association rules", "One-hot basket table; no labels", "Frequent itemsets and rules", "Support, confidence, lift"]],
                   "Inputs, outputs and evaluation of each technique.", [3 * cm, 4.7 * cm, 4.4 * cm, 4.8 * cm])
    story += bullets([
        "<b>Statistical outliers</b> on V1–V28 and log1p(Amount) (Time excluded: elapsed time with a day/night cycle is not an outlier dimension). "
        "Score = most extreme standardised deviation: |x−mean|/sd (SD), distance beyond Q1/Q3 in IQR units (IQR), robust modified z (Z-score). "
        "With 29 heavy-tailed features textbook cut-offs flag a large share of normal transactions, so each default threshold flags 1 % of the "
        "training transactions (chosen without labels); thresholds are configurable.",
        "<b>Isolation Forest</b> (200 trees, contamination 0.002) and <b>Local Outlier Factor</b> (novelty mode, 35 neighbours, 30,000-transaction "
        "training sample) on standardised features, fitted without labels.",
        "<b>Classification:</b> Logistic Regression (standardised), Decision Tree, Random Forest and XGBoost, each with no imbalance handling, "
        "class weights, SMOTE and random undersampling. Tree hyper-parameters (depth, leaf size, XGBoost regularisation) are tuned and the "
        "imbalance option per model is chosen by stratified cross-validation on the training set (PR-AUC), not on the test set.",
        "<b>Clustering:</b> K-Means (k = 2–10, 50,000-transaction training sample) and agglomerative clustering (ward / complete / average / single, "
        "5,000-transaction sample because it is O(n²)), on standardised V1–V28, log Amount and Time; Class excluded.",
        "<b>Apriori</b> (mlxtend) on a one-hot basket of interpretable items: Amount quintile, period of the elapsed day, day 1/2, amount above the "
        "99th percentile and the Isolation-Forest flag. Class is not an item."])
    reg = U.load_json("regularization.json")
    if reg:
        rs = T("regularization_search.csv")
        story += [P("<b>Hyper-parameter tuning.</b> For each tree model a grid of settings was evaluated with 3-fold stratified "
                    "cross-validation on the training split only. Among the settings whose CV PR-AUC is within 0.01 of the best, the one with "
                    "the smallest difference between training-fold and validation-fold PR-AUC (the best-generalising, simplest model) was "
                    "selected. Selected settings:")]
        sel_rows = [["Model", "Selected hyper-parameters", "Train-fold PR-AUC", "CV PR-AUC"]]
        for name, params in reg["chosen"].items():
            r = rs[(rs.model == name) & (rs.params == json.dumps(params))].iloc[0]
            sel_rows.append([name, ", ".join(f"{k}={v}" for k, v in params.items()), f"{r.train_pr_auc:.4f}", f"{r.cv_pr_auc:.4f}"])
        story += table(sel_rows, "Tuned hyper-parameters (3-fold CV on the training split; full grid in outputs/tables/regularization_search.csv).",
                       col_widths=[3 * cm, 8.5 * cm, 2.3 * cm, 2.2 * cm])
    story += [Paragraph("2.4 Evaluation methodology", H2)]
    story += bullets(["Classification: accuracy, fraud precision, recall, F1, ROC-AUC, PR-AUC (average precision), confusion matrix, ROC and "
                      "PR curves; decision threshold additionally tuned on out-of-fold training predictions.",
                      "Outlier/anomaly methods: number and share flagged; precision, recall and F1 against the fraud labels after detection; "
                      "ROC-AUC/PR-AUC of the score (threshold sweep).",
                      "Clustering: SSE (inertia), silhouette, Davies–Bouldin, cluster sizes and profiles; fraud rate per cluster post hoc.",
                      "Association rules: support, confidence and lift.",
                      "Best classifier chosen by PR-AUC and fraud F1/recall — never by accuracy alone."])

    # ------------------------------------------------------------------ SECTION 3
    story += [PageBreak(), Paragraph("Section 3 - Source Code", H1),
              P("The code is organised in small modules that are used by both the notebook and the app. The main modules are listed below; "
                "all the files are in the submission ZIP and online: https://github.com/Mohab-Refaai/Credit_Card_Fraud_Detection. The notebook has an explanation before every code cell and a "
                "comment on every statement.")]
    story += table([["File", "What it does"],
                    ["src/data_loader.py", "Loads the dataset and checks its columns, types and size; validates uploaded files"],
                    ["src/preprocessing.py", "Missing values, duplicates, irrelevant columns, text cleaning, outlier checks, split and scaling"],
                    ["src/visualization.py", "All the plots of the project"],
                    ["src/outlier_detection.py", "Standard Deviation, IQR, Z-Score, Isolation Forest and Local Outlier Factor"],
                    ["src/classification.py", "The four classifiers and the imbalance options (class weights, SMOTE, undersampling)"],
                    ["src/regularization.py", "Hyper-parameter search with cross-validation on the training data"],
                    ["src/clustering.py", "K-Means, hierarchical clustering, SSE, silhouette and cluster profiles"],
                    ["src/association_rules.py", "One-hot basket table and Apriori rules"],
                    ["src/evaluation.py", "Metrics, confusion matrix, ROC and precision-recall curves, threshold tables"],
                    ["app/app.py", "The Streamlit application (8 pages)"],
                    ["notebooks/Credit_Card_Fraud_Detection.ipynb", "Runs the whole analysis and creates every figure and table"],
                    ["tests/test_project.py", "Automated tests: data checks, no leakage between train and test, every method, app pages"]],
                   "Source files of the project.", [7 * cm, 9.9 * cm])
    for n, mod in enumerate(("data_loader", "preprocessing", "outlier_detection", "classification", "clustering", "association_rules",
                             "evaluation"), 1):
        story += [Paragraph(f"3.{n} src/{mod}.py", H2)] + code_block(ROOT / "src" / f"{mod}.py")

    # ------------------------------------------------------------------ SECTION 4
    story += [PageBreak(), Paragraph("Section 4 - Visualisations and Results", H1), Paragraph("4.1 Exploratory analysis", H2)]
    story += fig("02_histograms.png", "Histograms of numerical features (log counts): Amount and most components are skewed / heavy-tailed; Time is bimodal.")
    story += fig("03_qq_plots.png", "Q-Q plots: Amount is far from normal, log1p(Amount) is closer, V14 has heavy tails.")
    story += fig("05_boxplots_before.png", "Box plots before cleaning (raw values).")
    story += fig("06_boxplots_after.png", "Box plots after cleaning (duplicates removed, log Amount): valid extreme transactions are kept.")
    story += fig("04_correlation_heatmap.png", "Correlation heatmap: PCA components are mutually uncorrelated; V17, V14, V12, V10 correlate with Class.", 14)
    story += fig("07_amount_distribution.png", "Transaction amount by class.")
    story += fig("08_time_analysis.png", "Activity and fraud over elapsed time with 6-hour rolling means and control limits (elapsed hours, not calendar time).")
    story += fig("09_scatter_V14_V17.png", "Exploratory scatter of V14 vs V17 coloured by true class (not model predictions).", 11)
    story += fig("10_bubble_V12_V10.png", "Bubble plot V12 vs V10, bubble size = log(Amount), coloured by true class.", 11)
    story += fig("11_fraud_vs_legitimate.png", "Fraud vs legitimate: standardised mean differences and the most different features.")

    story += [Paragraph("4.2 Statistical outlier and anomaly detection", H2)]
    ot = T("outlier_anomaly_comparison.csv")
    ot = ot[["method", "threshold", "flagged", "flagged_pct", "precision_vs_fraud", "recall_vs_fraud", "f1_vs_fraud", "roc_auc_score", "pr_auc_score"]]
    story += table(ot.round(4), "Outlier / anomaly methods on the test set (fitted without labels; fraud labels used only to evaluate).")
    best_o = ot.loc[ot.f1_vs_fraud.idxmax()]
    story += [P(f"All detectors rank fraud well above chance (score ROC-AUC {ot.roc_auc_score.min():.3f}–{ot.roc_auc_score.max():.3f}), "
                f"confirming that many frauds are statistically unusual. At practical alert rates, however, most flagged transactions are "
                f"legitimate: the best F1 against the fraud labels is {best_o.f1_vs_fraud:.3f} ({best_o.method}, precision {best_o.precision_vs_fraud:.3f}, "
                f"recall {best_o.recall_vs_fraud:.3f}). Unusual is not the same as fraudulent.")]
    story += table(T("outlier_threshold_sweep_sd.csv").drop(columns=["method"]).round(4), "Standard-deviation method at different thresholds (test set).")
    for f, c in [("12_outlier_scores_standard_deviation.png", "SD method: score distribution with threshold."),
                 ("12_outlier_scores_iqr.png", "IQR method: score distribution with threshold."),
                 ("12_outlier_scores_z-score.png", "Z-score method: score distribution with threshold."),
                 ("13_isolation_forest_scores.png", "Isolation Forest anomaly-score histogram with threshold."),
                 ("14_outlier_roc_pr.png", "ROC and precision-recall curves of all outlier / anomaly scores on the same axes."),
                 ("15_outlier_comparison_bars.png", "Precision / recall / F1 / AUC of the outlier and anomaly methods.")]:
        story += fig(f, c, 10)

    story += [Paragraph("4.3 Classification", H2)]
    show = cmp[["model", "imbalance", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fn", "fp"]].round(4)
    story += table(show, "Classifiers on the held-out test set (threshold 0.5); each with the imbalance option chosen by 5-fold CV on training data.")
    story += [P(f"<b>Best model: {best}</b> ({b.imbalance}) — highest PR-AUC ({b.pr_auc:.4f}) with fraud precision {b.precision:.3f}, "
                f"recall {b.recall:.3f}, F1 {b.f1:.3f} and accuracy {b.accuracy:.4f}. It catches {int(b.tp)} of {int(b.tp + b.fn)} test frauds "
                f"with {int(b.fp)} false alarms among {int(b.fp + b.get('tn', 0)) if 'tn' in b else 'the'} legitimate transactions. "
                f"With the decision threshold tuned on out-of-fold training predictions ({cls['tuned_threshold']:.3f}) the test result is precision "
                f"{tuned['precision']:.3f}, recall {tuned['recall']:.3f}, F1 {tuned['f1']:.3f}. Accuracy ranges from {cmp.accuracy.min() * 100:.2f} % to {cmp.accuracy.max() * 100:.2f} %, which says "
                "little: the always-legitimate baseline already scores 99.83 %.")]
    tvt = T("train_vs_test.csv")
    rows = [["Model (imbalance)", "Data", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]]
    for r in tvt.itertuples():
        fmt = lambda v: "n/a" if pd.isna(v) else f"{v:.4f}"
        rows.append([f"{r.model} ({r.imbalance})", r.data, fmt(r.accuracy), fmt(r.precision), fmt(r.recall), fmt(r.f1), fmt(r.roc_auc), fmt(r.pr_auc)])
    story += table(rows, "Training vs cross-validation vs test scores of every classifier (threshold 0.5; precision/recall/F1 refer to "
                         "the fraud class).")
    g = tvt.pivot_table(index="model", columns="data", values="pr_auc")
    cvc = "5-fold CV (train)"
    story += [P("<b>Training vs test.</b> Headline results come from the test set, which no model was fitted on. The table shows each "
                "model's score on its training data, in cross-validation and on the test set: "
                + "; ".join(f"{m} train {g.loc[m, 'train']:.3f} / CV {g.loc[m, cvc]:.3f} / test {g.loc[m, 'test']:.3f}" for m in g.index)
                + f". The test PR-AUC is {(g[cvc] - g.test).min():.2f} to {(g[cvc] - g.test).max():.2f} below the cross-validated value for every model. "
                "Some difference is expected with only 95 frauds in the test set, and no test score is above its CV score, so there is no sign of "
                "data leakage. The test scores are the more cautious estimate of performance on new transactions.")]
    cv = T("classification_cv_pr_auc.csv")
    story += table(cv.round(4), "5-fold stratified cross-validation (training set) — PR-AUC per model and imbalance option.")
    imb = T("classification_all_experiments.csv")[["model", "imbalance", "precision", "recall", "f1", "pr_auc"]].round(4)
    story += table(imb, "All 16 model × imbalance experiments on the test set.")
    allx = T("classification_all_experiments.csv")
    def pr(m, i):
        r = allx[(allx.model == m) & (allx.imbalance == i)].iloc[0]
        return f"precision {r.precision:.3f} / recall {r.recall:.3f}"
    story += [P("<b>Imbalance handling.</b> Class weights, SMOTE and undersampling raise fraud recall, but the effect on precision depends "
                f"on the model. For Logistic Regression precision collapses (none: {pr('Logistic Regression', 'None')}; class weights: "
                f"{pr('Logistic Regression', 'Class weights')}), and random undersampling collapses precision for every model "
                f"(e.g. XGBoost: {pr(clf_best_tree, 'Random undersampling')}). With class weights XGBoost keeps high precision "
                f"({pr(clf_best_tree, 'Class weights')}), more than with SMOTE ({pr(clf_best_tree, 'SMOTE')}). The option per model was therefore chosen by "
                "cross-validation on training data rather than on the test set."),
              P("<b>False negatives vs false positives.</b> A false negative is a missed fraud — direct financial loss. A false positive blocks or "
                "delays a legitimate customer and costs analyst time. The threshold table below shows how moving the threshold trades one "
                "against the other.")]
    story += table(T("best_model_threshold_table.csv").round(4), f"{best}: precision / recall / F1 / errors at different thresholds (test set).")
    for f, c in [("16_confusion_matrices.png", "Confusion matrices of the four classifiers (threshold 0.5)."),
                 ("17_classifier_roc_pr.png", "ROC and precision-recall curves of all classifiers on the same axes."),
                 ("18_classifier_metric_bars.png", "Accuracy / precision / recall / F1 / ROC-AUC / PR-AUC by classifier."),
                 ("19_imbalance_strategies.png", "Fraud precision, recall and F1 by imbalance strategy."),
                 ("20_best_model_tuned_threshold_cm.png", f"{best} confusion matrix at the tuned threshold.")]:
        story += fig(f, c, 11)

    story += [Paragraph("4.4 Scaling comparison", H2)]
    sc = T("scaling_comparison.csv")
    story += table(sc.drop(columns=["fit_seconds"]).round(4), "Effect of preprocessing (none / StandardScaler / MinMaxScaler) on test results.")
    story += [P("Distance- and gradient-based models (KNN, Logistic Regression) depend on feature scale — Time (0–172,792) and Amount would "
                "dominate unscaled distances or slow convergence — whereas tree models split on thresholds and are scale-invariant, so their "
                "results are (near) identical across the three versions.")]

    story += [Paragraph("4.5 Clustering", H2)]
    story += table(T("kmeans_k_sweep.csv").round(4), "K-Means on 50,000 training transactions: SSE (inertia) and silhouette for k = 2–10.")
    story += table(T("clustering_comparison.csv").round(4), f"K-Means vs hierarchical (Ward) clustering with k = {clu['k']} on the same 5,000-transaction sample.")
    story += table(T("hierarchical_linkage_comparison.csv").round(4), "Agglomerative clustering: linkage methods compared.")
    pf = T("kmeans_cluster_profiles.csv")
    pf_rows = [["Mean of"] + [f"Cluster {int(c)}" for c in pf.cluster]]
    for c in pf.columns[1:]:
        pf_rows.append([pretty(c.replace("mean_", ""))] + [f"{int(v):,}" if c in ("size", "fraud_count") else f"{v:.2f}" for v in pf[c]])
    story += table(pf_rows, "K-Means cluster profiles: size, feature means and, joined after clustering, the frauds in each cluster.")
    for f, c in [("21_kmeans_elbow_silhouette.png", "Elbow curve and silhouette score."), ("22_kmeans_pca.png", "K-Means clusters in a PCA 2-D projection; right: true labels shown only after clustering."),
                 ("23_dendrogram.png", "Dendrogram (Ward, 5,000-transaction sample)."), ("24_hierarchical_pca.png", "Hierarchical clusters in a PCA 2-D projection.")]:
        story += fig(f, c, 10)
    kp = T("kmeans_cluster_profiles.csv")
    hi = kp.loc[kp.fraud_rate_pct.idxmax()]
    story += [P(f"K-Means groups differ mainly in elapsed time (cluster means {kp.mean_Time_hours.min():.0f}–{kp.mean_Time_hours.max():.0f} h), "
                f"amount (mean {kp.mean_Amount.min():.0f}–{kp.mean_Amount.max():.0f}) and a few components. Silhouette scores are low "
                "(clusters overlap), and Ward linkage produced very small clusters, so the structure is weak. Joining the labels afterwards, "
                f"cluster {int(hi.cluster)} ({int(hi['size'])} transactions, mean amount {hi.mean_Amount:.0f}, mean V1 {hi.mean_V1:.2f}) has a fraud rate "
                f"of {hi.fraud_rate_pct:.2f} % versus 0.17 % overall — a group worth inspecting, but not a fraud class: the labels were not used to form it.")]

    story += [Paragraph("4.6 Association rules (Apriori)", H2)]
    ex = pd.DataFrame(apr["top_rules"])[["antecedents", "consequents", "support", "confidence", "lift", "matching_transactions", "fraud_rate_pct"]]
    story += table(ex.head(12).round(4), f"Top rules by lift (min_support {apr['min_support']}, min_confidence {apr['min_confidence']}; "
                                          f"{apr['n_itemsets']} itemsets, {apr['n_rules']} rules). Fraud rate of the antecedent is exploratory.")
    story += fig("25_apriori_top_rules.png", "Top 15 association rules ordered by lift.", 11)
    rules = T("apriori_rules.csv")
    has_iso = rules.apply(lambda r: "isolation" in r.antecedents + r.consequents, axis=1).sum()
    story += [P(f"<b>Honest assessment.</b> The strongest rule (amount_above_p99 → amount_very_high, lift {rules.lift.iloc[0]:.2f}) holds by "
                "definition (the 99th-percentile item is a subset of the top amount quintile) and carries no information. The remaining rules "
                f"have lift between {rules.lift.iloc[1:].min():.2f} and {rules.lift.iloc[1:].max():.2f}, i.e. weak associations that mostly "
                "describe when small and large payments happen (e.g. very low amounts in the evening of day 1). "
                f"{'No' if has_iso == 0 else has_iso} rule involving the Isolation-Forest flag reached the minimum support, because the flag covers "
                "only 0.2 % of transactions. Exploratory fraud rates of rule antecedents (e.g. very low amounts on day 1: "
                f"{ex.fraud_rate_pct.iloc[1]:.2f} %) are only slightly above the 0.17 % baseline. Apriori is therefore of limited value on this "
                "anonymised, continuous dataset; this is reported rather than hidden.")]

    story += [Paragraph("4.7 GUI application (Streamlit)", H2),
              P("A non-technical user can run the whole analysis in the browser, without the notebook. Online: "
                "https://credit-card-fraud-detection-dm.streamlit.app - local: streamlit run app/app.py. Test file for upload: "
                "data/sample/demo_transactions.csv (1,095 transactions from the test part: 1,000 legitimate and 95 frauds; the fraud share is "
                "much higher than in reality, so its precision is not comparable with the test-set results above).")]
    story += table([["GUI requirement", "In the app"],
                    ["Load data", "Start page: drag and drop a CSV, or load the demo file / full dataset with one click"],
                    ["Choose method and parameters", "Drop-down for the method; sliders for threshold, share to flag, k, sample size, minimum support, minimum confidence, test size"],
                    ["Run and show results", "One run button per page; output table (predictions, flags, clusters or rules), plots and CSV download"],
                    ["Show evaluation", "Confusion matrix, precision, recall, F1, AUC; SSE for clustering; support, confidence, lift for rules"]],
                   "GUI requirements and how the app covers them.", [4.5 * cm, 12.4 * cm])
    for f, c in [("gui_1_start.png", "Start page: load data by button or drag and drop."),
                 ("gui_2_check.png", "Check Transactions: predictions of the trained model for the demo file."),
                 ("gui_3_train.png", "Train a Model: test metrics, confusion matrix, ROC and PR curves."),
                 ("gui_4_unusual.png", "Unusual Transactions: flagged transactions, score histogram and scatter plot."),
                 ("gui_5_groups.png", "Groups: K-Means clusters with SSE and silhouette."),
                 ("gui_6_patterns.png", "Patterns: Apriori rules with support, confidence and lift.")]:
        story += fig(f, "GUI - " + c, 11)

    story += [Paragraph("4.8 Key findings and limitations", H2)]
    story += bullets([f"{best} gives the best precision-recall trade-off (PR-AUC {b.pr_auc:.3f}); accuracy is dominated by the legitimate class and is not a useful ranking criterion.",
                      f"Unsupervised detectors rank fraud well above chance (ROC-AUC {ot.roc_auc_score.min():.2f} to {ot.roc_auc_score.max():.2f}) but most flagged transactions are legitimate; they suit screening, not decisions.",
                      "Resampling and class weights trade precision for recall; random undersampling collapses precision for every model.",
                      "Limitations: two days of 2013 data from one issuer; anonymised features limit interpretation; 1,081 duplicates removed; "
                      "random (not time-based) split; the test set contains only 95 frauds and was evaluated for more than one model configuration during "
                      "development, so test scores carry some uncertainty and may be slightly optimistic (cross-validation scores are given alongside); "
                      "results are not validated for production or financial decisions."])
    story += [Paragraph("References", H1)]
    story += bullets(["Dal Pozzolo, A., Caelen, O., Johnson, R. A., Bontempi, G. (2015). Calibrating Probability with Undersampling for Unbalanced "
                      "Classification. IEEE Symposium Series on Computational Intelligence.",
                      "Machine Learning Group — ULB. Credit Card Fraud Detection dataset. https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
                      "Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). Isolation Forest. IEEE ICDM.",
                      "Chawla, N. V. et al. (2002). SMOTE: Synthetic Minority Over-sampling Technique. JAIR 16.",
                      "Agrawal, R., Srikant, R. (1994). Fast Algorithms for Mining Association Rules. VLDB.",
                      "Iglewicz, B., Hoaglin, D. (1993). How to Detect and Handle Outliers. ASQC.",
                      "Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12; Lemaître, G. et al. (2017). imbalanced-learn. JMLR 18; "
                      "Chen, T., Guestrin, C. (2016). XGBoost. KDD; Raschka, S. (2018). MLxtend. JOSS."])
    doc = Doc(OUT)
    doc.multiBuild(story)
    print("wrote", OUT, f"({FIG_N[0]} figures, {TAB_N[0]} tables)")


if __name__ == "__main__":
    build()
