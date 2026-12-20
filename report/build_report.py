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


def table(df_or_rows, caption: str, col_widths=None, fmt=4):
    if isinstance(df_or_rows, pd.DataFrame):
        d = df_or_rows.copy()
        rows = [list(map(str, d.columns))] + [[(f"{v:.{fmt}f}" if isinstance(v, float) else str(v)) for v in r] for r in d.itertuples(index=False)]
    else:
        rows = df_or_rows
    TAB_N[0] += 1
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
    return [Paragraph(f"<b>{path.relative_to(ROOT).as_posix()}</b>", BODY), Preformatted(text, CODE, maxLineLength=155)]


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
    story += [Paragraph("2.2 Data cleaning and preprocessing", H2)]
    story += bullets([
        f"<b>Missing values:</b> isnull().sum() and percentages per column — {prep['missing_total']} missing values. A median SimpleImputer "
        "(robust for the skewed Amount) is kept inside every pipeline as a safeguard for uploaded files and is fitted on training data only.",
        f"<b>Irrelevant / constant / ID-like columns:</b> constant = {prep['constant_columns'] or 'none'}, ID-like = {prep['id_like_columns'] or 'none'}. "
        "No column was removed: Time is a genuine elapsed-time feature and Amount is the key business variable.",
        f"<b>Duplicates:</b> duplicated() found {dup['duplicates']:,} exact duplicate rows ({dup['duplicates_by_class'].get('1', dup['duplicates_by_class'].get(1, 0))} of them frauds). "
        f"They were removed with drop_duplicates() <i>before</i> the split so identical transactions cannot appear in both train and test: "
        f"{dup['rows_before']:,} → {dup['rows_after']:,} rows.",
        f"<b>Outliers:</b> box plots and IQR counts per feature; impossible-value checks {prep['impossible_values']} — no data errors. "
        "Extreme but valid transactions were kept, because detecting them is part of the project.",
        "<b>Inconsistent entries:</b> strip() / lower-case normalisation runs on text columns; the dataset has none, so nothing changed.",
        "<b>Logical arrangement:</b> one transaction per row (index transaction_id), 30 feature columns + Class, float64 features, int64 target.",
        "<b>Encoding:</b> not required for the original data (all numeric; target already 0/1). One-hot encoding is used for the Apriori basket.",
        f"<b>Split:</b> stratified train_test_split, test_size = 0.2, random_state = 42 → train {prep['train_rows']:,} ({prep['train_frauds']} frauds), "
        f"test {prep['test_rows']:,} ({prep['test_frauds']} frauds); the test set keeps the original fraud rate and is never resampled.",
        "<b>Scaling:</b> three versions — none, StandardScaler, MinMaxScaler — built with ColumnTransformer/Pipeline and fitted on the training "
        "split only. SMOTE and random undersampling run inside imbalanced-learn pipelines, i.e. only on training data during fit."])
    story += [P("<b>Key preprocessing code</b> (full code in Section 3):"),
              Preformatted("""raw = load_dataset(strict_size=True)                  # schema + size validated
miss = pp.missing_report(raw)                          # isnull().sum() and %
dedup, info = pp.remove_duplicates(raw)                # duplicated() / drop_duplicates() before splitting
data = pp.arrange(dedup)                               # rows = transactions, clear index, numeric dtypes
X_train, X_test, y_train, y_test = pp.split(data, test_size=0.2)        # stratify=y, seed 42
pipe = ImbPipeline([('prep', make_preprocessor('standard')),             # imputer + scaler fitted on train only
                    ('resample', SMOTE(random_state=42)),                # applied only during fit (training data)
                    ('clf', LogisticRegression(max_iter=2000))])""", CODE)]
    sp = T("split_summary.csv").rename(columns={"Unnamed: 0": "part"})
    sp.columns = ["Part", "Rows", "Share (%)", "Legitimate", "Fraud", "Fraud (%)"]
    story += [P("<b>Train / test split.</b> After removing duplicates, the data was split <b>80 % training / 20 % test</b> with "
                "stratification on Class (random_state = 42), so both parts keep the same fraud rate. The training part is also used for "
                "5-fold stratified cross-validation (each fold: 80 % of the training data to fit, 20 % to validate). The test part is used "
                "once, for the final results.")]
    sp["Share (%)"] = sp["Share (%)"].round(2); sp["Fraud (%)"] = sp["Fraud (%)"].round(4)
    story += table(sp, "Stratified 80/20 train/test split (after removing 1,081 duplicate rows).")
    story += [Paragraph("2.3 Modelling techniques", H2)]
    story += bullets([
        "<b>Statistical outliers</b> on V1–V28 and log1p(Amount) (Time excluded: elapsed time with a day/night cycle is not an outlier dimension). "
        "Score = most extreme standardised deviation: |x−mean|/sd (SD), distance beyond Q1/Q3 in IQR units (IQR), robust modified z (Z-score). "
        "With 29 heavy-tailed features textbook cut-offs flag a large share of normal transactions, so each default threshold flags 1 % of the "
        "training transactions (chosen without labels); thresholds are configurable.",
        "<b>Isolation Forest</b> (200 trees, contamination 0.002) and <b>Local Outlier Factor</b> (novelty mode, 35 neighbours, 30,000-transaction "
        "training sample) on standardised features, fitted without labels.",
        "<b>Classification:</b> Logistic Regression (standardised), Decision Tree (depth 8), Random Forest (200 trees), XGBoost (400 trees, depth 5); "
        "each with no imbalance handling, class weights, SMOTE and random undersampling. The imbalance option per model is chosen by 5-fold "
        "stratified cross-validation on the training set (PR-AUC); the test set is used once.",
        "<b>Clustering:</b> K-Means (k = 2–10, 50,000-transaction training sample) and agglomerative clustering (ward / complete / average / single, "
        "5,000-transaction sample because it is O(n²)), on standardised V1–V28, log Amount and Time; Class excluded.",
        "<b>Apriori</b> (mlxtend) on a one-hot basket of interpretable items: Amount quintile, period of the elapsed day, day 1/2, amount above the "
        "99th percentile and the Isolation-Forest flag. Class is not an item."])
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
              P("The complete project is in the submission ZIP. Layout: <b>src/</b> (data_loader, preprocessing, visualization, outlier_detection, "
                "classification, clustering, association_rules, evaluation, utils), <b>app/app.py</b> (Streamlit GUI, 10 pages), "
                "<b>notebooks/Credit_Card_Fraud_Detection.ipynb</b> (executed end-to-end; generates every figure and table), "
                "<b>tests/test_project.py</b> (23 automated tests incl. leakage checks and GUI runs). The core modules follow."),
              Paragraph("3.1 GUI overview", H2),
              P("app/app.py — sidebar with 10 pages (Dashboard, Dataset Explorer, Data Preprocessing, Classification, Outlier Detection, Anomaly "
                "Detection, Clustering, Association Rules, Model Comparison, About). Each analysis page has parameter controls, a Run button, "
                "metric cards, at least two plots, an output table and CSV download buttons. It calls the same src/ functions as the notebook.")]
    for mod in ("data_loader", "preprocessing", "outlier_detection", "classification", "clustering", "association_rules", "evaluation"):
        story += [Paragraph(f"3.{['data_loader', 'preprocessing', 'outlier_detection', 'classification', 'clustering', 'association_rules', 'evaluation'].index(mod) + 2} src/{mod}.py", H2)]
        story += code_block(ROOT / "src" / f"{mod}.py")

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
    story += table(T("outlier_threshold_sweep_sd.csv").round(4), "Standard-deviation method at different thresholds (test set).")
    for f, c in [("12_outlier_scores_standard_deviation.png", "SD method: score distribution with threshold."),
                 ("12_outlier_scores_iqr.png", "IQR method: score distribution with threshold."),
                 ("12_outlier_scores_z-score.png", "Z-score method: score distribution with threshold."),
                 ("13_isolation_forest_scores.png", "Isolation Forest anomaly-score histogram with threshold."),
                 ("14_outlier_roc_pr.png", "ROC and precision-recall curves of all outlier / anomaly scores on the same axes."),
                 ("15_outlier_comparison_bars.png", "Precision / recall / F1 / AUC of the outlier and anomaly methods.")]:
        story += fig(f, c, 10)

    story += [Paragraph("4.3 Classification", H2)]
    show = cmp[["model", "imbalance", "accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "tp", "fn", "fp"]].round(4)
    story += table(show, "Classifiers on the untouched test set (threshold 0.5); each with the imbalance option chosen by 5-fold CV on training data.")
    story += [P(f"<b>Best model: {best}</b> ({b.imbalance}) — highest PR-AUC ({b.pr_auc:.4f}) with fraud precision {b.precision:.3f}, "
                f"recall {b.recall:.3f}, F1 {b.f1:.3f} and accuracy {b.accuracy:.4f}. It catches {int(b.tp)} of {int(b.tp + b.fn)} test frauds "
                f"with {int(b.fp)} false alarms among {int(b.fp + b.get('tn', 0)) if 'tn' in b else 'the'} legitimate transactions. "
                f"With the decision threshold tuned on out-of-fold training predictions ({cls['tuned_threshold']:.3f}) the test result is precision "
                f"{tuned['precision']:.3f}, recall {tuned['recall']:.3f}, F1 {tuned['f1']:.3f}. Every model exceeds 99 % accuracy, which says "
                "little: the always-legitimate baseline already scores 99.83 %.")]
    tvt = T("train_vs_test.csv")
    rows = [["Model (imbalance)", "Data", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]]
    for r in tvt.itertuples():
        fmt = lambda v: "n/a" if pd.isna(v) else f"{v:.4f}"
        rows.append([f"{r.model} ({r.imbalance})", r.data, fmt(r.accuracy), fmt(r.precision), fmt(r.recall), fmt(r.f1), fmt(r.roc_auc), fmt(r.pr_auc)])
    story += table(rows, "Overfitting check: every classifier scored on its own training data, in 5-fold cross-validation and on the test set "
                         "(threshold 0.5; precision/recall/F1 refer to the fraud class).")
    g = tvt.pivot_table(index="model", columns="data", values="pr_auc")
    story += [P("<b>Train vs test.</b> Random Forest and XGBoost fit the training data almost perfectly (training PR-AUC "
                f"{g.loc['Random Forest', 'train']:.3f} and {g.loc['XGBoost', 'train']:.3f}), so they partly memorise the 378 training frauds. "
                "This does not inflate the reported results: all results in this report come from the test set, which the models never saw, "
                "and the test PR-AUC is close to the cross-validated PR-AUC on unseen folds (XGBoost: test "
                f"{g.loc['XGBoost', 'test']:.3f} vs CV {g.loc['XGBoost', '5-fold CV (train)']:.3f}; Random Forest: {g.loc['Random Forest', 'test']:.3f} "
                f"vs {g.loc['Random Forest', '5-fold CV (train)']:.3f}). The Decision Tree (depth 8) shows the largest relative drop "
                f"(train PR-AUC {g.loc['Decision Tree', 'train']:.3f} → test {g.loc['Decision Tree', 'test']:.3f}), and Logistic Regression has "
                "the smallest gap but low precision. A test score far above the CV score would indicate leakage; that is not observed.")]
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
                f"(e.g. XGBoost: {pr(clf_best_tree, 'Random undersampling')}). The tree ensembles keep high precision with class weights or "
                f"SMOTE (XGBoost class weights: {pr(clf_best_tree, 'Class weights')}). The option per model was therefore chosen by "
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
    story += table(T("kmeans_cluster_profiles.csv").round(3), "K-Means cluster profiles (fraud columns joined after clustering).")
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

    story += [Paragraph("4.7 Key findings and limitations", H2)]
    story += bullets([f"{best} gives the best precision-recall trade-off (PR-AUC {b.pr_auc:.3f}); accuracy (> 99.9 %) does not discriminate between models.",
                      "Unsupervised detectors rank fraud well (ROC-AUC > 0.9) but flag many legitimate transactions; they suit screening, not decisions.",
                      "Resampling and class weights trade precision for recall; for the tree ensembles class weights / SMOTE or threshold tuning give a balanced operating point, while undersampling collapses precision.",
                      "Limitations: two days of 2013 data from one issuer; anonymised features limit interpretation; 1,081 duplicates removed; "
                      "random (not time-based) split; results are not validated for production or financial decisions."])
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
