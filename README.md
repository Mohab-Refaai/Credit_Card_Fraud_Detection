# Credit Card Fraud Detection Using Data Mining Techniques

## 1. Overview
A complete data-mining project on 284,807 real credit-card transactions: data understanding and cleaning, exploratory
visualisation, statistical outlier detection, machine-learning anomaly detection, supervised classification with imbalance
handling, clustering and association-rule mining — plus a Streamlit GUI, an executed Jupyter notebook and a PDF report.

## 2. Problem statement
Only 0.17 % of transactions are fraudulent. The goal is to flag suspicious transactions for review / blocking, compare
classification algorithms, find unusual transactions without labels, discover groups of transactions and explore associations
between interpretable transaction characteristics. **An anomaly is not necessarily a fraud.**

## 3. Dataset
Credit Card Fraud Detection (Machine Learning Group, ULB), <https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>,
licence DbCL v1.0. The ZIP includes it as `data/raw/creditcard.csv`; it is not in the GitHub repository because of its size (144 MB), and the
code downloads it automatically when it is missing (source: downloaded from the identical public mirror
<https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv>, verified: 284,807 × 31, 492 frauds — see
`data/README.md`). To download it yourself:
```powershell
curl -L -o data/raw/creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

## 4. Project structure
```
data/raw/creditcard.csv        dataset          data/README.md   source, checksum, licence
notebooks/Credit_Card_Fraud_Detection.ipynb     executed notebook (generates every figure/table)
notebooks/build_notebook.py    script that writes the notebook (cell_comments.py holds the explanations and comments)
src/  data_loader · preprocessing · visualization · outlier_detection · classification · clustering ·
      regularization (hyper-parameter search) · association_rules · evaluation · utils
app/app.py                     Streamlit GUI (8 pages)
data/sample/                   demo CSV files to drag and drop into the app
outputs/figures  tables  models  results       generated outputs
report/Credit_Card_Fraud_Detection_Report.pdf  final report (the plots are in the notebook; report/build_report.py rebuilds it; pipeline_chart.py draws the pipeline)
report/Streamlit_App_Guide.pdf one-page guide to the app
tests/test_project.py          23 automated tests (data, leakage, methods, GUI)
requirements.txt
```

## 5. Technologies
Python 3.11, pandas, NumPy, SciPy, scikit-learn, imbalanced-learn, XGBoost, mlxtend, Matplotlib, Seaborn, Streamlit,
ReportLab, Jupyter (nbconvert), pytest.

## 6. Installation
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 7. Run the notebook
```powershell
jupyter notebook notebooks/Credit_Card_Fraud_Detection.ipynb
```
or re-execute it end-to-end (≈ 20–30 min on a laptop CPU; regenerates all outputs):
```powershell
python notebooks/build_notebook.py
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=5400 notebooks/Credit_Card_Fraud_Detection.ipynb
python report/build_report.py
```

## 8. Run the Streamlit app
```powershell
streamlit run app/app.py
```
Online version: <https://credit-card-fraud-detection-dm.streamlit.app>

Locally open <http://localhost:8501>. On the **Start** page click **Load demo file**, or drag in
`data/sample/demo_transactions.csv` (or any CSV with the same columns), then use the analysis pages. Each page has parameters, a **Run** button, metrics, plots, an output table and CSV
downloads (processed data, predictions, anomalies, clusters, rules, evaluation).

## 9. Algorithms
| Family | Methods | Label used for fitting? |
|---|---|---|
| Statistical outliers | Standard Deviation, IQR, robust Z-score on V1–V28 + log Amount | No |
| Anomaly detection | Isolation Forest, Local Outlier Factor | No |
| Classification | Logistic Regression, Decision Tree, Random Forest, XGBoost (+ class weights / SMOTE / undersampling) | Yes |
| Clustering | K-Means, Agglomerative (ward / complete / average / single) | No |
| Association rules | Apriori on discretised amount, time-of-day, day, high-amount and anomaly items | No |

Leakage safeguards: duplicates removed before splitting; stratified 80/20 split (seed 42); imputers, scalers and resamplers
fitted on training data only inside pipelines; the test set is never resampled; `Class` is never an input to unsupervised methods.

## 10. Evaluation metrics
Classification: accuracy, fraud precision, recall, F1, ROC-AUC, PR-AUC (average precision), confusion matrix, ROC/PR curves,
threshold analysis. Outliers/anomalies: number and share flagged and precision/recall/F1/AUC against the labels after detection.
Clustering: SSE, silhouette, Davies–Bouldin, cluster profiles. Rules: support, confidence, lift.
**Accuracy alone is misleading** — predicting every transaction as legitimate already gives 99.83 %.

## 11. Limitations
Two days of 2013 data from one issuer; anonymised PCA features (no business interpretation, PCA fitted by the provider on all
data); random rather than time-ordered split; LOF and hierarchical clustering run on documented samples for computational
reasons; outputs are predictions for study purposes, not validated financial decisions.

## 12. Expected outputs
`outputs/figures/*.png` (25+ figures), `outputs/tables/*.csv` (comparison and result tables), `outputs/results/*.json`
(machine-readable results used by the app and the report), `outputs/models/*.joblib` (best classifier, Isolation Forest, K-Means),
`report/Credit_Card_Fraud_Detection_Report.pdf`.

## 13. Tests
```powershell
python -m pytest -q tests
```
