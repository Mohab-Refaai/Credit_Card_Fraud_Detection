"""One-page user guide for the Streamlit app: report/Streamlit_App_Guide.pdf
Usage: python report/build_app_guide.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "Streamlit_App_Guide.pdf"
APP_URL = "https://credit-card-fraud-detection-dm.streamlit.app"
REPO_URL = "https://github.com/Mohab-Refaai/Credit_Card_Fraud_Detection"

ss = getSampleStyleSheet()
T = ParagraphStyle("t", parent=ss["Title"], fontSize=16, leading=19, spaceAfter=2, textColor=colors.HexColor("#1b3a5c"))
B = ParagraphStyle("b", parent=ss["BodyText"], fontSize=8.3, leading=10.6, spaceAfter=2)
H = ParagraphStyle("h", parent=B, fontName="Helvetica-Bold", fontSize=9.2, textColor=colors.HexColor("#1b3a5c"), spaceBefore=3)
C = ParagraphStyle("c", parent=B, fontSize=7.5, leading=9.2, spaceAfter=0)


HC = ParagraphStyle("hc", parent=C, textColor=colors.white, fontName="Helvetica-Bold")


def cell(t, header=False):
    return Paragraph(t, HC if header else C)


rows = [["Page", "What it does", "Buttons / controls", "You get"],
        ["🏠 Start".replace("🏠 ", ""), "Load the data to analyse.",
         "<b>Load demo file</b> — 1,095 test transactions (95 fraud), fast.<br/><b>Load full dataset</b> — all 284,807.<br/>"
         "<b>Drag and drop a CSV</b> — your own file (Time, V1–V28, Amount, optional Class).",
         "Row count, fraud share, preview; <b>Data quality</b>: missing values, duplicates, download of the cleaned file."],
        ["Check Transactions", "Scores every transaction with the already-trained XGBoost model (no retraining).",
         "<b>Alert threshold</b> slider — probability above which a transaction is 'Predicted Fraud'.<br/><b>Check transactions</b>.",
         "Fraud probability per transaction, number flagged; if Class exists: accuracy, precision, recall, F1, PR-AUC, confusion matrix, "
         "probability histogram. <b>Download results</b>."],
        ["Train a Model", "Trains a new model on part of the loaded data and tests it on the rest.",
         "<b>Algorithm</b> (Logistic Regression, Decision Tree, Random Forest, XGBoost); <b>Handle rare fraud by</b> (none, class weights, "
         "SMOTE, undersampling); <b>Test size</b>; <b>Alert threshold</b>; Advanced: seed. <b>Train and test</b>.",
         "Test metrics and training scores side by side, confusion matrix, ROC and PR curves, prediction table; "
         "<b>Download predictions / evaluation</b>."],
        ["Unusual Transactions", "Finds statistically unusual transactions without using the labels.",
         "<b>Method</b> (Standard Deviation, IQR, Z-Score, Isolation Forest); <b>Flag the most unusual … %</b> slider. "
         "<b>Find unusual transactions</b>.",
         "Number flagged, score threshold, score histogram with threshold line, scatter plot; with Class: how many flagged were fraud "
         "(precision, recall, ROC-AUC). <b>Download</b>."],
        ["Groups (Clustering)", "Splits transactions into groups of similar ones (labels not used).",
         "<b>Method</b> (K-Means / Hierarchical); <b>Number of groups k</b>; <b>Transactions to use</b> (sample). <b>Make groups</b>.",
         "SSE, silhouette, group sizes, 2-D plot of the groups, group profiles with fraud share. <b>Download groups</b>."],
        ["Patterns (Apriori)", "Finds characteristics that appear together (amount size, time of day, day).",
         "<b>Minimum support</b>, <b>Minimum confidence</b>, <b>Show top … rules</b>. <b>Find patterns</b>.",
         "Rules table with support, confidence, lift; bar chart of top rules. <b>Download rules</b>."],
        ["Results", "Shows the saved results of the full experiment (notebook).", "Expand a section; <b>Download</b> any table.",
         "Classifier comparison, train-vs-test table, outlier methods, clustering, rules, ROC/PR and confusion-matrix figures."],
        ["About", "Project and dataset summary.", "—", "Data source, methods, limitations."]]

table = Table([[cell(c, i == 0) for c in r] for i, r in enumerate(rows)], colWidths=[2.6 * cm, 3.7 * cm, 6.0 * cm, 5.3 * cm], repeatRows=1)
table.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1b3a5c")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6fa")]),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
for i in range(len(rows[0])):
    rows[0][i] = rows[0][i]

story = [Paragraph("Credit Card Fraud Detection — Streamlit App Guide", T),
         Paragraph(f"<b>Open online:</b> {APP_URL} &nbsp;·&nbsp; <b>Run locally:</b> <font face='Courier'>streamlit run app/app.py</font> "
                   f"&nbsp;·&nbsp; <b>Code:</b> {REPO_URL}", B),
         Paragraph("Quick start", H),
         Paragraph("1) On <b>Start</b>, click <b>Load demo file</b> (or drag in <font face='Courier'>data/sample/demo_transactions.csv</font>). "
                   "2) Open <b>Check Transactions</b> and press <b>Check transactions</b> to see which transactions the model predicts as fraud. "
                   "3) Try the other pages; every page has its settings at the top, one <b>run</b> button to run, results below and a "
                   "<b>Download</b> button. The left sidebar shows which file is loaded.", B),
         Spacer(1, 3), table, Spacer(1, 4),
         Paragraph("Test files", H),
         Paragraph("<font face='Courier'>data/sample/demo_transactions.csv</font> — 1,095 transactions (1,000 legitimate, 95 fraud) taken only "
                   "from the test part of the data, so the model never saw them; includes Class, so the app shows accuracy. "
                   "<font face='Courier'>data/sample/demo_transactions_no_label.csv</font> — 300 transactions without Class (prediction only).", B),
         Paragraph("Reading the results", H),
         Paragraph("<b>Precision</b>: of the transactions flagged, how many were really fraud. <b>Recall</b>: of the real frauds, how many were "
                   "caught. <b>F1</b>: balance of the two. <b>PR-AUC</b>: overall quality for rare fraud (1 = perfect). <b>Accuracy</b> is "
                   "always about 99.8 % here because almost all transactions are legitimate, so it is not a useful score on its own. "
                   "<b>Lower threshold</b> = more frauds caught but more false alarms. <b>Suspicious</b> / <b>Predicted Fraud</b> are model "
                   "outputs, not confirmed fraud.", B)]

SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.2 * cm, bottomMargin=1.0 * cm,
                  title="Streamlit App Guide").build(story)
print("wrote", OUT)
