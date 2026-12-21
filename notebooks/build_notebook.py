"""Generates notebooks/Credit_Card_Fraud_Detection.ipynb. The notebook IS the experiment run: executing it produces
every figure (outputs/figures), table (outputs/tables), model (outputs/models) and result file (outputs/results).

python notebooks/build_notebook.py
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/Credit_Card_Fraud_Detection.ipynb
"""
import ast
import sys
from pathlib import Path

import nbformat as nbf

M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

# 1 ---------------------------------------------------------------------------------------------------------------
cells += [M("""# Credit Card Fraud Detection Using Data Mining Techniques
## 1. Project Introduction
Card fraud is rare but costly. This project analyses **284,807 real card transactions** (European cardholders,
September 2013; ULB Machine Learning Group, Kaggle *mlg-ulb/creditcardfraud*) with five data-mining techniques:

| Technique | Uses the label? | Question answered |
|---|---|---|
| Statistical outlier detection (SD, IQR, Z-score) | No (label only for post-hoc evaluation) | Which transactions are statistically unusual? |
| ML anomaly detection (Isolation Forest, LOF) | No | Which transactions are isolated / in low-density regions? |
| Classification (Logistic Regression, Decision Tree, Random Forest, XGBoost) | Yes | Is a transaction likely fraudulent? |
| Clustering (K-Means, hierarchical) | No | Which groups of similar transactions exist? |
| Association rules (Apriori) | No | Which discretised transaction characteristics co-occur? |

**Important:** an *anomaly* is an unusual transaction, not necessarily a fraud. All numbers below are produced by this notebook."""),
          C("""# Imports and reproducibility
import sys, warnings, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings('ignore')

import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from IPython.display import display
from src import utils as U, preprocessing as pp, visualization as viz, evaluation as ev
from src.data_loader import load_dataset, SOURCE_KAGGLE, SOURCE_MIRROR
from src import outlier_detection as od, classification as clf, clustering as cl, association_rules as ar

U.set_seed(U.SEED); U.setup_style(); U.ensure_dirs()
pd.set_option('display.max_columns', 40); pd.set_option('display.width', 160)
%matplotlib inline
def show(fig, name):            # save every figure to outputs/figures and display it
    U.save_fig(fig, name, close=False); plt.show(); plt.close(fig)
print('project root:', ROOT)""")]

# 2 ---------------------------------------------------------------------------------------------------------------
cells += [M("""## 2. Problem Definition
* **Domain:** financial fraud detection.
* **Problem:** fraudulent card transactions are about 0.17 % of all transactions. Reviewing every transaction manually is impossible;
  the bank needs to rank / flag transactions for review and blocking.
* **Decisions supported:** which transactions to send to a fraud analyst or to block, how to trade missed frauds (false negatives,
  direct financial loss) against false alarms (false positives, customer friction and review cost).
* **Why data mining:** patterns of fraud are hidden in 30 numerical features; supervised models learn them from labelled history,
  while unsupervised methods find unusual or similar transactions without labels (useful for new fraud types)."""),
          M("## 3. Dataset Loading"),
          C("""# Load the real dataset and validate the schema and the published size (284,807 rows / 492 frauds)
raw = load_dataset(strict_size=True)
print('source (original):', SOURCE_KAGGLE)
print('file used        :', U.RAW_CSV.name, '- downloaded from the public mirror', SOURCE_MIRROR)
print('shape:', raw.shape)
display(raw.head()); display(raw.tail())""")]

# 4 ---------------------------------------------------------------------------------------------------------------
cells += [M("## 4. Dataset Understanding"),
          C("""print('columns:', list(raw.columns))
print(raw.dtypes.value_counts())
num_cols = raw.select_dtypes('number').columns.tolist(); cat_cols = raw.select_dtypes(exclude='number').columns.tolist()
print(f'numerical columns: {len(num_cols)}  |  categorical/text columns: {len(cat_cols)} {cat_cols}')
display(raw.describe().T.round(3))"""),
          C("""# Target variable and class imbalance
counts = raw['Class'].value_counts().sort_index()
dist = pd.DataFrame({'class': ['Legitimate (0)', 'Fraud (1)'], 'transactions': counts.values,
                     'percent': (counts.values / counts.sum() * 100).round(4)})
display(dist)
print(f'Imbalance ratio: {counts[0] / counts[1]:.0f} legitimate transactions per fraud')
print(f'A model that always predicts "legitimate" would reach {counts[0] / counts.sum() * 100:.2f}% accuracy and catch 0 frauds.')"""),
          M("""**Target:** `Class` = 1 for a fraudulent transaction, 0 for a legitimate one.
**Features:** `Time` (seconds elapsed since the first transaction in the file — not a clock time or date), `Amount` (transaction amount)
and `V1..V28`, principal components of the original (confidential) features.
**Limitations of the anonymised PCA features:** their business meaning is unknown, so results cannot be explained in terms of merchant,
location or card behaviour; the PCA was fitted by the data provider on the whole dataset; and the components are already centred and
decorrelated, so classic correlation-based feature analysis is limited. The row order is not used as time."""),
          C("show(viz.class_bar_pie(raw), '01_class_distribution_bar_pie.png')")]

# 5 ---------------------------------------------------------------------------------------------------------------
cells += [M("## 5. Data Cleaning"),
          M("### 5.1 Missing values"),
          C("""miss = pp.missing_report(raw)
display(miss.T)
print('total missing values:', int(miss['missing'].sum()))"""),
          M("No missing values were found. A median `SimpleImputer` is still placed inside every preprocessing pipeline as a safeguard "
            "for uploaded files (median because `Amount` is strongly skewed); it is fitted on training data only."),
          M("### 5.2 Irrelevant, ID-like and constant columns"),
          C("""print('constant columns:', pp.constant_columns(raw))
print('ID-like columns  :', pp.id_like_columns(raw))
print('Time is kept: it is elapsed time (a genuine feature), not a row identifier; Amount is kept as the key business variable.')"""),
          M("### 5.3 Duplicate records"),
          C("""print('duplicated() ->', int(raw.duplicated().sum()), 'exact duplicate rows')
dedup, dup_info = pp.remove_duplicates(raw)
print(dup_info)
print('shape before:', raw.shape, ' after:', dedup.shape)"""),
          M("Exact duplicates (identical time, amount and all 28 components) are removed **before** the train/test split so the same "
            "transaction cannot appear in both sets (which would inflate test scores). The duplicates include frauds, so the fraud count "
            "drops slightly; this is reported, not hidden."),
          M("### 5.4 Outlier inspection (data errors vs valid extremes)"),
          C("""print('impossible-value checks:', pp.impossible_values(dedup))
iqr_tab = pp.iqr_outlier_counts(dedup, pp.FEATURES)
U.save_table(iqr_tab, 'iqr_outliers_per_feature.csv'); display(iqr_tab.head(10))"""),
          C("""show(viz.boxplots(dedup, pp.FEATURES[1:], 'Box plots BEFORE cleaning (raw values, all transactions)'), '05_boxplots_before.png')"""),
          M("No impossible values exist (no negative amounts or times, no time beyond 48 h, target strictly 0/1, all values finite). "
            "Many points lie outside the IQR whiskers, but they are **valid extreme transactions** — exactly what fraud and anomaly "
            "detection must find — so none is deleted or clipped. After cleaning (deduplication, log view of Amount) the box plots below "
            "show the same valid extremes:"),
          C("""show(viz.boxplots(dedup, pp.FEATURES[1:], 'Box plots AFTER cleaning (duplicates removed, Amount shown as log1p; valid outliers kept)', log_amount=True), '06_boxplots_after.png')"""),
          M("### 5.5 Inconsistent entries"),
          C("""text_cols = pp.text_columns(dedup)
dedup, changed = pp.clean_text(dedup)
print('string columns:', text_cols, '| entries changed by strip()/lower():', changed)
print('Column names stripped of whitespace on load:', all(c == c.strip() for c in dedup.columns))"""),
          M("The dataset has no text or categorical columns, so `strip()` / category unification change nothing; the step runs anyway "
            "(and in the GUI for uploaded files).")]

# 6 ---------------------------------------------------------------------------------------------------------------
cells += [M("## 6. Data Preprocessing"),
          M("### 6.1 Logical arrangement"),
          C("""data = pp.arrange(dedup)
print(data.index.name, data.shape, '| dtypes:', data.dtypes.value_counts().to_dict())
display(data.head(3))"""),
          M("### 6.2 Categorical encoding\nAll 30 inputs are numeric and the target is already encoded as 0/1, so no One-Hot or Label encoding is required. "
            "Encoding **is** used for association rules, where discretised items are one-hot encoded into a basket table (Section 12)."),
          M("### 6.3 Stratified train/test split (before any fitting)"),
          C("""X_train, X_test, y_train, y_test = pp.split(data, test_size=0.2)
split_tab = pd.DataFrame({'rows': [len(y_train), len(y_test)], 'frauds': [int(y_train.sum()), int(y_test.sum())],
                          'fraud_pct': [y_train.mean() * 100, y_test.mean() * 100]}, index=['train', 'test']).round(4)
U.save_table(split_tab, 'train_test_split.csv'); display(split_tab)"""),
          M("### 6.4 Scaling versions (fitted on the training split only)"),
          C("""versions = pp.processed_versions(X_train, X_test)
cols = ['Time', 'V1', 'V14', 'Amount']
scale_tab = pd.concat({k: v[0][cols].describe().T[['mean', 'std', 'min', 'max']] for k, v in versions.items()}).round(3)
U.save_table(scale_tab, 'scaling_versions_summary.csv'); display(scale_tab)
prep_info = {'raw_shape': list(raw.shape), 'duplicates': dup_info, 'missing_total': int(miss['missing'].sum()),
             'constant_columns': pp.constant_columns(raw), 'id_like_columns': pp.id_like_columns(raw),
             'impossible_values': pp.impossible_values(data), 'text_columns': text_cols,
             'train_rows': len(y_train), 'test_rows': len(y_test), 'train_frauds': int(y_train.sum()), 'test_frauds': int(y_test.sum())}
U.save_json(prep_info, 'preprocessing.json')""")]

# 7 ---------------------------------------------------------------------------------------------------------------
cells += [M("## 7. Exploratory Data Analysis"),
          C("show(viz.histograms(data), '02_histograms.png')"),
          M("*Histograms:* Amount and most components are heavily skewed / heavy-tailed; Time is bimodal (two days with a night-time dip)."),
          C("show(viz.qq_plots(data), '03_qq_plots.png')"),
          M("*Q-Q plots:* Amount is far from normal; log1p(Amount) is closer; V14 has heavy tails — so mean/sd rules need care."),
          C("show(viz.correlation_heatmap(data), '04_correlation_heatmap.png')"),
          M("*Correlation:* V1..V28 are uncorrelated with each other (PCA); Amount and Time correlate with some components; several components (V17, V14, V12, V10) correlate with Class."),
          C("show(viz.amount_distribution(data), '07_amount_distribution.png')"),
          C("show(viz.time_analysis(data), '08_time_analysis.png')"),
          M("*Time:* activity follows a day/night cycle over the two days; the fraud **rate** rises at night when legitimate volume is low. "
            "`Time` is elapsed seconds, not a calendar time series, so the plot uses elapsed hours."),
          C("show(viz.scatter_by_class(data, 'V14', 'V17'), '09_scatter_V14_V17.png')"),
          C("show(viz.bubble_by_class(data, 'V12', 'V10'), '10_bubble_V12_V10.png')"),
          C("show(viz.fraud_vs_legit(data), '11_fraud_vs_legitimate.png')"),
          M("These exploratory plots use the **true labels**; they are not model predictions.")]

# 8 ---------------------------------------------------------------------------------------------------------------
cells += [M("""## 8. Statistical Outlier Detection
Unsupervised: statistics are fitted on the **training features only**, without `Class`. Applied to V1..V28 and log1p(Amount)
(Time excluded — elapsed time with a day/night cycle is not an outlier dimension). A transaction's score is its most extreme
standardised deviation across these features.
* **Standard Deviation:** |x − mean| / sd
* **IQR:** distance beyond [Q1, Q3] in IQR units
* **Z-score:** robust modified z = 0.6745·(x − median)/MAD

With 29 heavy-tailed features the textbook cut-offs (3 sd, 1.5 IQR, z 3.5) flag a large share of normal transactions, so each method's
default threshold is set **without labels** to flag 1 % of the training transactions; thresholds are configurable in the GUI."""),
          C("""stat_methods = [od.SDMethod(), od.IQRMethod(), od.ZScoreMethod()]
out_rows, out_scores = [], {}
for m in stat_methods:
    m.fit(X_train)
    od.set_threshold(m, round(od.calibrate_threshold(m, X_train, 0.01), 2))
    s, f = m.score(X_test), m.predict(X_test)
    out_scores[m.name] = s
    r = ev.binary_metrics(y_test, f, s)
    out_rows.append({'method': m.name, 'threshold': getattr(m, 'k', getattr(m, 'threshold', None)), 'flagged': int(f.sum()),
                     'flagged_pct': f.mean() * 100, 'fraud_among_flagged': r['tp'], 'precision_vs_fraud': r['precision'],
                     'recall_vs_fraud': r['recall'], 'f1_vs_fraud': r['f1'], 'roc_auc_score': r['roc_auc'], 'pr_auc_score': r['pr_auc']})
    top = m.per_feature(X_test).idxmax(axis=1).to_numpy()
    tab = od.flagged_table(X_test, y_test, s, f, top)
    U.save_table(tab[tab.flag != 'Normal'], f"outliers_{m.name.replace(' ', '_').lower()}.csv")
    print(f'{m.name}: {int(f.sum())} flagged test transactions'); display(tab.head(5))
stat_table = pd.DataFrame(out_rows).set_index('method').round(4)
display(stat_table)"""),
          C("""for m in stat_methods:
    thr = getattr(m, 'k', getattr(m, 'threshold', None))
    show(viz.score_histogram(out_scores[m.name], y_test, thr, f'{m.name}: score distribution with threshold (test set)', 'outlier score'),
         f"12_outlier_scores_{m.name.replace(' ', '_').lower()}.png")"""),
          C("""# Different thresholds for the SD method (labels used only to evaluate)
sweep = pd.concat([ev.threshold_table(y_test, out_scores['Standard Deviation'], thresholds=(3, 4, 5, 6, 8, 10, 12, 15)).assign(method='Standard Deviation')])
U.save_table(sweep, 'outlier_threshold_sweep_sd.csv', index=False); display(sweep.round(3))""")]

# 9 ---------------------------------------------------------------------------------------------------------------
cells += [M("""## 9. Machine Learning Anomaly Detection
**Isolation Forest** isolates points with random splits; anomalies need fewer splits. **Local Outlier Factor** compares local density
(novelty mode, fitted on a 30,000-transaction training sample because LOF is quadratic). Both are fitted on standardised training features
**without the label**; fraud labels are compared only after detection."""),
          C("""iso = od.IsolationForestDetector(contamination=0.002, n_estimators=200).fit(X_train)
lof = od.LOFDetector(n_neighbors=35, contamination=0.002, sample=30000).fit(X_train)
ml_rows = []
for m in (iso, lof):
    s, f = m.score(X_test), m.predict(X_test)
    out_scores[m.name] = s
    r = ev.binary_metrics(y_test, f, s)
    ml_rows.append({'method': m.name, 'threshold': 'contamination=0.002', 'flagged': int(f.sum()), 'flagged_pct': f.mean() * 100,
                    'fraud_among_flagged': r['tp'], 'precision_vs_fraud': r['precision'], 'recall_vs_fraud': r['recall'],
                    'f1_vs_fraud': r['f1'], 'roc_auc_score': r['roc_auc'], 'pr_auc_score': r['pr_auc']})
    tab = od.flagged_table(X_test, y_test, s, f)
    U.save_table(tab[tab.flag != 'Normal'], f"anomalies_{m.name.replace(' ', '_').lower()}.csv")
joblib.dump(iso, U.MODEL_DIR / 'isolation_forest.joblib')
iso_thr = float(-iso.model_.offset_) if hasattr(iso.model_, 'offset_') else 0.0
show(viz.score_histogram(out_scores['Isolation Forest'], y_test, 0.0, 'Isolation Forest anomaly score with threshold (score > 0 => anomaly)',
                         'anomaly score (-decision_function)'), '13_isolation_forest_scores.png')
outlier_table = pd.concat([stat_table, pd.DataFrame(ml_rows).set_index('method')]).round(4)
U.save_table(outlier_table, 'outlier_anomaly_comparison.csv'); display(outlier_table)"""),
          C("""show(ev.plot_roc_pr({k: (y_test, v) for k, v in out_scores.items()}, viz.MODEL_COLORS, ' — outlier / anomaly scores vs fraud labels'),
     '14_outlier_roc_pr.png')
show(viz.metric_bars(outlier_table.rename(columns={'precision_vs_fraud': 'precision', 'recall_vs_fraud': 'recall', 'f1_vs_fraud': 'f1',
                                                    'roc_auc_score': 'roc_auc'}), ['precision', 'recall', 'f1', 'roc_auc'],
                     'Outlier / anomaly methods compared with the fraud labels (test set)', viz.MODEL_COLORS), '15_outlier_comparison_bars.png')
U.save_json(outlier_table.reset_index().to_dict(orient='records'), 'outlier_results.json')""")]

# 10 --------------------------------------------------------------------------------------------------------------
cells += [M("""## 10. Classification
Stratified 80/20 split (seed 42); the test set keeps the real 0.17 % fraud rate and is never resampled.
Each model is an `imblearn` Pipeline: median imputer (+ StandardScaler for Logistic Regression) → optional resampler → classifier,
so SMOTE / undersampling are applied **only inside `fit`, i.e. only to training data**.
Imbalance options compared: none, class weights, SMOTE, random undersampling."""),
          M("""### 10.0 Hyper-parameter tuning
The tree models use tuned hyper-parameters that control model complexity — tree depth, minimum leaf size, and for XGBoost
min_child_weight, L2 penalty (reg_lambda), gamma and row/column subsampling. They were chosen by `src/regularization.py` with
3-fold stratified cross-validation **on the training split only**: among settings whose CV PR-AUC is within 0.01 of the best,
the one with the smallest train-CV difference was taken. The rule uses training data only."""),
          C("""reg = pd.read_csv(U.TABLE_DIR / 'regularization_search.csv')
display(reg.round(4))
print('Tuned settings used below:')
for name in clf.MODEL_NAMES:
    print(f'  {name:20s}', clf.DEFAULTS[name])"""),
          C("""results, probas, pipes = [], {}, {}
for name in clf.MODEL_NAMES:
    for imb in clf.IMBALANCE:
        pipe, proba, m = clf.fit_evaluate(name, imb, X_train, y_train, X_test, y_test)
        results.append(m); probas[(name, imb)] = proba; pipes[(name, imb)] = pipe
        print(f"{name:20s} {imb:21s} acc={m['accuracy']:.4f} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
              f"PR-AUC={m['pr_auc']:.3f} ({m['fit_seconds']:.0f}s)")
all_results = pd.DataFrame(results)
U.save_table(all_results, 'classification_all_experiments.csv', index=False)"""),
          C("""# Best imbalance option per model, chosen on 5-fold stratified CV of the TRAINING set (PR-AUC), not on the test set
from sklearn.model_selection import StratifiedKFold, cross_val_score
cv = StratifiedKFold(5, shuffle=True, random_state=U.SEED)
cv_rows = []
for name in clf.MODEL_NAMES:
    for imb in clf.IMBALANCE:
        if name == 'Random Forest' and imb in ('SMOTE', 'None', 'Class weights'):
            params = dict(n_estimators=100)     # lighter forest for CV speed (documented)
        else:
            params = {}
        pos_w = float((y_train == 0).sum() / (y_train == 1).sum())
        sc = cross_val_score(clf.make_pipeline(name, imb, pos_weight=pos_w, **params), X_train, y_train, cv=cv,
                             scoring='average_precision', n_jobs=1)
        cv_rows.append({'model': name, 'imbalance': imb, 'cv_pr_auc_mean': sc.mean(), 'cv_pr_auc_std': sc.std()})
cv_table = pd.DataFrame(cv_rows).round(4)
U.save_table(cv_table, 'classification_cv_pr_auc.csv', index=False); display(cv_table)
chosen = cv_table.loc[cv_table.groupby('model').cv_pr_auc_mean.idxmax()].set_index('model')
display(chosen)"""),
          C("""# Final comparison table: each model with its CV-chosen imbalance option, evaluated on the held-out test set
final = []
for name in clf.MODEL_NAMES:
    imb = chosen.loc[name, 'imbalance']
    m = all_results[(all_results.model == name) & (all_results.imbalance == imb)].iloc[0].to_dict()
    final.append(m)
cmp = pd.DataFrame(final).set_index('model')[['imbalance', 'accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'tp', 'fn', 'fp', 'tn']]
U.save_table(cmp, 'classification_comparison.csv'); display(cmp.round(4))
best_name = cmp['pr_auc'].idxmax()
print('Best model by PR-AUC (with F1/recall as tie-breakers):', best_name, '-', cmp.loc[best_name, 'imbalance'])"""),
          M("### 10.1 Training vs cross-validation vs test scores"),
          C("""# Each final model scored on the data it was trained on and on the untouched test set
n_all = len(data)
split_summary = pd.DataFrame({'rows': [len(y_train), len(y_test), n_all],
                              'share_pct': [len(y_train) / n_all * 100, len(y_test) / n_all * 100, 100.0],
                              'legitimate': [int((y_train == 0).sum()), int((y_test == 0).sum()), int((data.Class == 0).sum())],
                              'fraud': [int(y_train.sum()), int(y_test.sum()), int(data.Class.sum())],
                              'fraud_pct': [y_train.mean() * 100, y_test.mean() * 100, data.Class.mean() * 100]},
                             index=['train', 'test', 'total (after removing duplicates)']).round(4)
U.save_table(split_summary, 'split_summary.csv'); display(split_summary)
tvt = []
for name in clf.MODEL_NAMES:
    imb = cmp.loc[name, 'imbalance']; pipe = pipes[(name, imb)]
    for part, X, y in (('train', X_train, y_train), ('test', X_test, y_test)):
        p = pipe.predict_proba(X)[:, 1]
        m = ev.binary_metrics(y, (p >= 0.5).astype(int), p)
        tvt.append({'model': name, 'imbalance': imb, 'data': part, **{k: m[k] for k in ('accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc')}})
    c = cv_table[(cv_table.model == name) & (cv_table.imbalance == imb)].iloc[0]
    tvt.append({'model': name, 'imbalance': imb, 'data': '5-fold CV (train)', 'pr_auc': c.cv_pr_auc_mean})
tvt = pd.DataFrame(tvt)
U.save_table(tvt, 'train_vs_test.csv', index=False)
gap = tvt.pivot_table(index='model', columns='data', values='pr_auc')
gap['train_minus_test'] = gap['train'] - gap['test']
display(tvt.round(4)); display(gap.round(4))"""),
          C("""fig, axes = plt.subplots(1, len(cmp), figsize=(5 * len(cmp), 4.2))
for ax, (name, r) in zip(axes, cmp.iterrows()):
    ev.plot_confusion(ax, np.array([[r.tn, r.fp], [r.fn, r.tp]]), f"{name}\\n({r.imbalance}, threshold 0.5)")
fig.tight_layout(); show(fig, '16_confusion_matrices.png')
show(ev.plot_roc_pr({n: (y_test, probas[(n, cmp.loc[n, 'imbalance'])]) for n in cmp.index}, viz.MODEL_COLORS, ' — classifiers (test set)'),
     '17_classifier_roc_pr.png')
show(viz.metric_bars(cmp, ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc'], 'Classifier comparison on the test set', viz.MODEL_COLORS),
     '18_classifier_metric_bars.png')"""),
          C("""# Imbalance handling: with vs without, for every model (test set)
pivot = all_results.pivot_table(index='model', columns='imbalance', values=['recall', 'precision', 'f1', 'pr_auc']).round(3)
U.save_table(pivot, 'imbalance_comparison.csv'); display(pivot)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), sharey=True)
for ax, metric in zip(axes, ['precision', 'recall', 'f1']):
    p = all_results.pivot(index='model', columns='imbalance', values=metric)[clf.IMBALANCE]
    p.plot.bar(ax=ax, rot=15, color=U.SERIES[:4], width=0.8, legend=ax is axes[0])
    ax.set_title(f'Fraud {metric} by imbalance strategy'); ax.set_ylim(0, 1)
fig.tight_layout(); show(fig, '19_imbalance_strategies.png')"""),
          C("""# Threshold analysis for the best model: threshold chosen on out-of-fold TRAINING predictions (max F1), then applied to test
from sklearn.model_selection import cross_val_predict
best_imb = cmp.loc[best_name, 'imbalance']
pos_w = float((y_train == 0).sum() / (y_train == 1).sum())
oof = cross_val_predict(clf.make_pipeline(best_name, best_imb, pos_weight=pos_w), X_train, y_train, cv=cv, method='predict_proba')[:, 1]
t_best, f1_oof = ev.best_f1_threshold(y_train, oof)
best_proba = probas[(best_name, best_imb)]
thr_tab = ev.threshold_table(y_test, best_proba)
U.save_table(thr_tab, 'best_model_threshold_table.csv', index=False); display(thr_tab.round(4))
tuned = ev.binary_metrics(y_test, (best_proba >= t_best).astype(int), best_proba)
print(f'threshold chosen on training folds: {t_best:.3f} (OOF F1 {f1_oof:.3f}) -> test:', {k: round(v, 4) for k, v in tuned.items()})
fig, ax = plt.subplots(figsize=(6, 4.5))
ev.plot_confusion(ax, np.array([[tuned['tn'], tuned['fp']], [tuned['fn'], tuned['tp']]]), f'{best_name} at tuned threshold {t_best:.2f}')
show(fig, '20_best_model_tuned_threshold_cm.png')
joblib.dump(pipes[(best_name, best_imb)], U.MODEL_DIR / 'best_classifier.joblib')
U.save_table(clf.predictions_table(X_test, y_test, best_proba, t_best), 'best_model_test_predictions.csv')"""),
          M("""**False negatives vs false positives.** A false negative is a missed fraud — direct financial loss and harm to the customer.
A false positive is a legitimate transaction flagged as fraud — analyst workload and a blocked, annoyed customer. Lowering the threshold
catches more fraud at the cost of more false alarms; the threshold table above quantifies that trade-off. Accuracy barely moves
(it is dominated by the 99.8 % legitimate class), so the models are compared on fraud precision, recall, F1 and PR-AUC."""),
          C("""# Scaling comparison (Section 8.4): same model, three preprocessing versions
sc_rows = []
for name, imb in [('Logistic Regression', 'None'), ('Decision Tree', 'None'), (best_name, best_imb)]:
    for scaling in ('none', 'standard', 'minmax'):
        _, p, m = clf.fit_evaluate(name, imb, X_train, y_train, X_test, y_test, scaling=scaling)
        sc_rows.append({'model': name, 'scaling': scaling, 'precision': m['precision'], 'recall': m['recall'], 'f1': m['f1'],
                        'pr_auc': m['pr_auc'], 'fit_seconds': m['fit_seconds']})
# K-Nearest Neighbours is distance-based: compare scaling on a 30,000-row training sample (KNN prediction is slow)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
Xs, _, ys, _ = pp.train_test_split(X_train, y_train, train_size=30000, stratify=y_train, random_state=U.SEED)
for scaling in ('none', 'standard', 'minmax'):
    knn = Pipeline([('prep', pp.make_preprocessor(scaling)), ('knn', KNeighborsClassifier(5, n_jobs=-1))]).fit(Xs, ys)
    p = knn.predict_proba(X_test)[:, 1]; m = ev.binary_metrics(y_test, (p >= 0.5).astype(int), p)
    sc_rows.append({'model': 'KNN (k=5, 30k train sample)', 'scaling': scaling, 'precision': m['precision'], 'recall': m['recall'],
                    'f1': m['f1'], 'pr_auc': m['pr_auc'], 'fit_seconds': None})
scaling_table = pd.DataFrame(sc_rows).round(4)
U.save_table(scaling_table, 'scaling_comparison.csv', index=False); display(scaling_table)
U.save_json({'comparison': cmp.reset_index().to_dict(orient='records'), 'cv': cv_table.to_dict(orient='records'),
             'best_model': best_name, 'best_imbalance': best_imb, 'tuned_threshold': t_best, 'tuned_test_metrics': tuned,
             'all_experiments': all_results.to_dict(orient='records'), 'scaling': scaling_table.to_dict(orient='records')},
            'classification_results.json')""")]

# 11 --------------------------------------------------------------------------------------------------------------
cells += [M("""## 11. Clustering
Unsupervised: `Class` is excluded from the inputs. Features: V1..V28, log1p(Amount), Time, standardised (scaler fitted on the clustering sample).
K-Means runs on a 50,000-transaction random training sample (k = 2..10, SSE and silhouette on 10,000 points); agglomerative clustering is
O(n²) in memory, so it uses a reproducible 5,000-transaction sample. Fraud labels are joined **after** clustering, for exploration only."""),
          C("""rng = np.random.default_rng(U.SEED)
km_idx = rng.choice(len(X_train), size=50000, replace=False)
F_km = cl.cluster_frame(X_train.iloc[km_idx]); y_km = y_train.iloc[km_idx].to_numpy()
Z_km, scaler_km = cl.scale(F_km, 'standard')
sweep_k = cl.kmeans_sweep(Z_km, range(2, 11))
U.save_table(sweep_k, 'kmeans_k_sweep.csv', index=False); display(sweep_k.round(4))
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(sweep_k.k, sweep_k.sse_inertia, marker='o', color=U.BLUE); axes[0].set(title='Elbow curve (SSE / inertia)', xlabel='k', ylabel='SSE')
axes[1].plot(sweep_k.k, sweep_k.silhouette_sample, marker='o', color=U.ORANGE); axes[1].set(title='Silhouette score vs k', xlabel='k', ylabel='silhouette')
show(fig, '21_kmeans_elbow_silhouette.png')"""),
          C("""K = int(sweep_k.loc[sweep_k.silhouette_sample.idxmax(), 'k'])
print('k with the highest silhouette:', K)
km = cl.run_kmeans(Z_km, K)
km_scores = cl.cluster_scores(Z_km, km.labels_)
km_profile = cl.profile(F_km, km.labels_, y_km)
U.save_table(km_profile.round(3), 'kmeans_cluster_profiles.csv'); display(km_profile.round(3))
P, evr = cl.pca_2d(Z_km)
show(viz.cluster_pca(P, km.labels_, evr, f'K-Means (k={K}) clusters, PCA 2-D projection', y_km), '22_kmeans_pca.png')
joblib.dump({'scaler': scaler_km, 'kmeans': km}, U.MODEL_DIR / 'kmeans.joblib')"""),
          C("""# Hierarchical (agglomerative) clustering on a 5,000-transaction sample; linkage methods compared
h_idx = rng.choice(len(X_train), size=5000, replace=False)
F_h = cl.cluster_frame(X_train.iloc[h_idx]); y_h = y_train.iloc[h_idx].to_numpy()
Z_h, _ = cl.scale(F_h, 'standard')
h_rows, h_models = [], {}
for link in ('ward', 'complete', 'average', 'single'):
    hc = cl.run_hierarchical(Z_h, K, link); h_models[link] = hc
    s = cl.cluster_scores(Z_h, hc.labels_)
    h_rows.append({'linkage': link, 'sse': s['sse'], 'silhouette': s['silhouette'], 'davies_bouldin': s['davies_bouldin'], 'sizes': s['sizes']})
link_table = pd.DataFrame(h_rows); U.save_table(link_table, 'hierarchical_linkage_comparison.csv', index=False); display(link_table.round(4))
km_h = cl.run_kmeans(Z_h, K)       # K-Means on the same 5,000 sample for a like-for-like comparison
from scipy.cluster.hierarchy import dendrogram
fig, ax = plt.subplots(figsize=(12, 4.5))
dendrogram(cl.dendrogram_linkage(Z_h, 'ward'), truncate_mode='lastp', p=30, ax=ax, color_threshold=None, above_threshold_color=U.GREY)
ax.set(title='Dendrogram (Ward linkage, 5,000-transaction sample, last 30 merges)', ylabel='Ward distance'); show(fig, '23_dendrogram.png')
P_h, evr_h = cl.pca_2d(Z_h)
show(viz.cluster_pca(P_h, h_models['ward'].labels_, evr_h, f'Hierarchical (Ward, k={K}) clusters, PCA 2-D projection', y_h), '24_hierarchical_pca.png')"""),
          C("""s_km_h, s_hc = cl.cluster_scores(Z_h, km_h.labels_), cl.cluster_scores(Z_h, h_models['ward'].labels_)
clu_cmp = pd.DataFrame({'K-Means': s_km_h, 'Hierarchical (Ward)': s_hc}).T
clu_cmp['sample'] = '5,000 training transactions'
U.save_table(clu_cmp, 'clustering_comparison.csv'); display(clu_cmp)
h_profile = cl.profile(F_h, h_models['ward'].labels_, y_h); U.save_table(h_profile.round(3), 'hierarchical_cluster_profiles.csv'); display(h_profile.round(3))
U.save_json({'k': K, 'kmeans_50k': km_scores, 'comparison_5k': {'K-Means': s_km_h, 'Hierarchical (Ward)': s_hc},
             'linkages': link_table.to_dict(orient='records'), 'kmeans_sweep': sweep_k.to_dict(orient='records')}, 'clustering_results.json')"""),
          M("Clusters describe groups of similar transactions; a cluster with a higher fraud rate is **not** a 'fraud class' — the labels were not used to form it.")]

# 12 --------------------------------------------------------------------------------------------------------------
cells += [M("""## 12. Association Rule Mining (Apriori, exploratory)
V1..V28 are anonymised, so rules on them would be meaningless. Items are built from interpretable attributes only: Amount quintile
(edges from training data), period of the elapsed day, day 1/2, amount above the training 99th percentile, and the unsupervised
Isolation-Forest anomaly flag. `Class` is **not** an item; the fraud rate of a rule's antecedent is shown afterwards for exploration."""),
          C("""edges = ar.fit_amount_edges(X_train['Amount']); p99 = float(X_train['Amount'].quantile(0.99))
basket = ar.build_basket(X_train, edges, p99, iso.predict(X_train))
U.save_table(basket.astype(int).head(1000), 'apriori_basket_sample.csv')
print('basket:', basket.shape); display(basket.head().astype(int))
itemsets, rules = ar.mine_rules(basket, min_support=0.01, min_confidence=0.3, max_len=3)
U.save_table(itemsets, 'apriori_frequent_itemsets.csv', index=False); U.save_table(rules, 'apriori_rules.csv', index=False)
print(len(itemsets), 'frequent itemsets;', len(rules), 'rules'); display(itemsets.head(10)); display(rules.head(15).round(4))"""),
          C("""top = rules.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(11, 6))
ax.barh([f"{a}  ->  {c}" for a, c in zip(top.antecedents, top.consequents)], top.lift, color=U.BLUE)
for i, (l, cf, s) in enumerate(zip(top.lift, top.confidence, top.support)):
    ax.text(l, i, f'  lift {l:.2f} | conf {cf:.2f} | supp {s:.3f}', va='center', fontsize=8, color=U.TEXT2)
ax.set(xlabel='lift', title='Top 15 association rules by lift'); ax.set_xlim(0, top.lift.max() * 1.5); show(fig, '25_apriori_top_rules.png')
# exploratory: real fraud rate of the transactions matching each top antecedent (Class used only here)
fr = [ar.antecedent_fraud_rate(basket, y_train, a) for a in rules.head(15).antecedents]
explore = rules.head(15).assign(matching_transactions=[f[0] for f in fr], fraud_rate_pct=[round(f[1], 3) for f in fr])
U.save_table(explore, 'apriori_rules_fraud_rate_exploratory.csv', index=False); display(explore.round(4))
print(f'baseline fraud rate in training data: {y_train.mean() * 100:.3f}%')
U.save_json({'n_transactions': len(basket), 'n_items': basket.shape[1], 'min_support': 0.01, 'min_confidence': 0.3,
             'n_itemsets': len(itemsets), 'n_rules': len(rules), 'top_rules': explore.to_dict(orient='records')}, 'apriori_results.json')"""),
          M("Rules involving the time-of-day items and amount bins mostly reflect the volume pattern of the data (lift close to 1 means weak "
            "association). Strong rules link the large-amount items to the Isolation-Forest flag. These are descriptive co-occurrences, "
            "not fraud rules; their limitations are discussed in the report.")]

# 13-14 -----------------------------------------------------------------------------------------------------------
cells += [M("## 13. Results Comparison"),
          C("""print('Classification (test set, each model with its CV-chosen imbalance option):'); display(cmp.round(4))
print('Outlier / anomaly detection (unsupervised, compared with fraud labels afterwards):'); display(outlier_table)
print('Clustering (5,000-transaction sample):'); display(clu_cmp)
print('Scaling:'); display(scaling_table.pivot(index='model', columns='scaling', values='pr_auc').round(4))"""),
          M("""## 14. Final Conclusion
* Accuracy is uninformative here: always predicting *legitimate* already scores 99.83 %.
  Models are therefore judged on fraud recall, precision, F1 and PR-AUC.
* The gradient-boosted model gives the best precision-recall trade-off (see Section 10 tables); the threshold can be moved to catch more
  frauds at the price of more false alarms.
* Unsupervised outlier and anomaly methods rank fraud well (ROC-AUC above 0.9) but, at practical alert rates, most flagged transactions
  are legitimate — unusual is not the same as fraudulent.
* Clustering shows groups driven by amount and time of day; fraud is spread unevenly but no cluster is a fraud class.
* Apriori on interpretable discretised attributes yields descriptive patterns only; the anonymised PCA features limit interpretability.
* The test set holds only 95 frauds and was evaluated for more than one model configuration during development, so test scores
  carry some uncertainty; cross-validation scores are reported alongside.
* Limitations: two days of data from 2013, anonymised features, no customer or merchant context, and results are not validated for
  production or financial decisions.""")]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).with_name("Credit_Card_Fraud_Detection.ipynb")
from cell_comments import annotate  # noqa: E402

annotate(nb)                                     # explanation before every code cell, comment on every statement
if "--keep-outputs" in sys.argv and out.exists():
    # reuse the outputs of the executed notebook; allowed only when the code of every cell is identical
    old_code = [c for c in nbf.read(out, 4).cells if c.cell_type == "code"]
    new_code = [c for c in nb.cells if c.cell_type == "code"]
    key = lambda c: ast.dump(ast.parse(c.source.replace("%matplotlib inline", "matplotlib_inline")))
    if [key(c) for c in old_code] != [key(c) for c in new_code]:
        raise SystemExit("The code changed: execute the notebook again instead of using --keep-outputs")
    for a, b in zip(old_code, new_code):
        b.outputs, b.execution_count = a.outputs, a.execution_count
nbf.write(nb, out)
print("wrote", out)
