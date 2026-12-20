"""Credit Card Fraud Detection — Streamlit GUI.

Run from the project root:  streamlit run app/app.py
Every page runs the same functions as the notebook (src/). Results are model outputs: wording is
'Predicted Fraud' / 'Suspicious Transaction', never a certain fraud verdict.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import association_rules as ar  # noqa: E402
from src import classification as clf  # noqa: E402
from src import clustering as cl  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src import outlier_detection as od  # noqa: E402
from src import preprocessing as pp  # noqa: E402
from src import utils as U  # noqa: E402
from src import visualization as viz  # noqa: E402
from src.data_loader import SOURCE_KAGGLE, SOURCE_MIRROR, SchemaError, load_dataset, load_uploaded  # noqa: E402

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")
U.setup_style()
PAGES = ["Dashboard", "Dataset Explorer", "Data Preprocessing", "Classification", "Outlier Detection", "Anomaly Detection",
         "Clustering", "Association Rules", "Model Comparison", "About Project"]


# ------------------------------------------------------------------------------------------------ data helpers
@st.cache_data(show_spinner="Loading the default dataset…")
def default_data() -> pd.DataFrame:
    return load_dataset()


@st.cache_data(show_spinner=False)
def clean_and_split(df: pd.DataFrame, test_size: float, seed: int):
    dedup, info = pp.remove_duplicates(df)
    data = pp.arrange(dedup)
    if data[U.TARGET].nunique() < 2 or data[U.TARGET].sum() < 5:
        raise ValueError("The data needs both classes and at least 5 fraud rows for a stratified split.")
    return data, info, pp.split(data, test_size=test_size, seed=seed)


def get_data() -> pd.DataFrame | None:
    return st.session_state.get("df")


def need_data() -> pd.DataFrame | None:
    df = get_data()
    if df is None:
        st.info("Load data first: open **Dataset Explorer** and click *Load default dataset* or upload a CSV.")
    return df


def fig_out(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def csv_button(df: pd.DataFrame, label: str, name: str, index=False):
    st.download_button(label, df.to_csv(index=index).encode(), file_name=name, mime="text/csv")


def metric_cards(m: dict, keys=("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")):
    labels = {"accuracy": "Accuracy", "precision": "Fraud precision", "recall": "Fraud recall", "f1": "Fraud F1",
              "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
    cols = st.columns(len(keys))
    for c, k in zip(cols, keys):
        c.metric(labels.get(k, k), "—" if k not in m or m[k] is None else f"{m[k]:.4f}")


def confusion_fig(m: dict, title: str):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ev.plot_confusion(ax, np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]), title)
    return fig


# ------------------------------------------------------------------------------------------------ sidebar
st.sidebar.title("💳 Fraud Detection")
page = st.sidebar.radio("Navigate", PAGES)
df_state = get_data()
st.sidebar.markdown("---")
if df_state is None:
    st.sidebar.caption("No data loaded.")
else:
    st.sidebar.caption(f"Loaded: {st.session_state.get('df_name', 'data')} — {len(df_state):,} rows, "
                       f"{int(df_state[U.TARGET].sum()):,} frauds")
st.sidebar.caption("Outputs are model predictions for study purposes, not verified fraud decisions.")


# ------------------------------------------------------------------------------------------------ pages
if page == "Dashboard":
    st.title("Credit Card Fraud Detection Using Data Mining")
    st.write("Classification, statistical outlier detection, Isolation Forest anomaly detection, clustering and Apriori "
             "on 284,807 real card transactions (ULB / Kaggle).")
    res, prep = U.load_json("classification_results.json"), U.load_json("preprocessing.json")
    if res and prep:
        best = next(r for r in res["comparison"] if r["model"] == res["best_model"])
        c = st.columns(5)
        c[0].metric("Transactions (after dedup)", f"{prep['train_rows'] + prep['test_rows']:,}")
        c[1].metric("Fraud share", f"{(prep['train_frauds'] + prep['test_frauds']) / (prep['train_rows'] + prep['test_rows']) * 100:.3f}%")
        c[2].metric(f"Best model: {res['best_model']}", f"PR-AUC {best['pr_auc']:.3f}")
        c[3].metric("Fraud recall (test, t=0.5)", f"{best['recall']:.3f}")
        c[4].metric("Accuracy (test)", f"{best['accuracy']:.4f}")
        st.caption("Accuracy is high for every model because 99.8% of transactions are legitimate; judge models on fraud recall, precision, F1 and PR-AUC.")
        a, b = st.columns(2)
        for col, f in ((a, "01_class_distribution_bar_pie.png"), (b, "17_classifier_roc_pr.png")):
            if (U.FIG_DIR / f).exists():
                col.image(str(U.FIG_DIR / f), use_container_width=True)
    else:
        st.info("Run the notebook once to generate the saved experiment results shown here. All analysis pages work without it.")

elif page == "Dataset Explorer":
    st.title("Dataset Explorer")
    a, b = st.columns([1, 2])
    if a.button("Load default dataset", type="primary"):
        try:
            st.session_state["df"], st.session_state["df_name"] = default_data(), "creditcard.csv (default)"
        except FileNotFoundError as e:
            st.error(str(e))
    up = b.file_uploader("…or upload a CSV with the same columns (Time, V1..V28, Amount, Class)", type=["csv"])
    if up is not None:
        try:
            st.session_state["df"], st.session_state["df_name"] = load_uploaded(up), up.name
            st.success(f"Loaded {up.name}")
        except (SchemaError, ValueError) as e:
            st.error(f"Invalid file: {e}")
    df = get_data()
    if df is not None:
        counts = df[U.TARGET].value_counts().reindex([0, 1], fill_value=0)
        c = st.columns(4)
        c[0].metric("Rows", f"{len(df):,}"); c[1].metric("Columns", df.shape[1])
        c[2].metric("Legitimate", f"{counts[0]:,} ({counts[0] / len(df) * 100:.3f}%)")
        c[3].metric("Fraud", f"{counts[1]:,} ({counts[1] / len(df) * 100:.3f}%)")
        t1, t2, t3 = st.tabs(["First / last rows", "Summary statistics", "Distributions"])
        with t1:
            st.dataframe(df.head(), use_container_width=True); st.dataframe(df.tail(), use_container_width=True)
        with t2:
            st.dataframe(df.describe().T.round(4), use_container_width=True)
            st.write(pd.DataFrame({"dtype": df.dtypes.astype(str)}).T)
        with t3:
            fig_out(viz.class_bar_pie(df))
            feat = st.selectbox("Feature histogram", pp.FEATURES, index=pp.FEATURES.index("Amount"))
            fig, ax = plt.subplots(figsize=(9, 3.6))
            for k in (0, 1):
                v = df.loc[df[U.TARGET] == k, feat]
                ax.hist(np.log1p(v) if feat == "Amount" else v, bins=60, density=True, alpha=0.55, color=U.CLASS_COLORS[k], label=U.CLASS_NAMES[k])
            ax.set(xlabel=f"log1p({feat})" if feat == "Amount" else feat, ylabel="density", title=f"{feat} by class"); ax.legend()
            fig_out(fig)

elif page == "Data Preprocessing":
    st.title("Data Preprocessing")
    df = need_data()
    if df is not None:
        miss = pp.missing_report(df)
        c = st.columns(4)
        c[0].metric("Missing values", int(miss.missing.sum()))
        c[1].metric("Duplicate rows", int(df.duplicated().sum()))
        c[2].metric("Constant columns", len(pp.constant_columns(df)))
        c[3].metric("Text columns", len(pp.text_columns(df)))
        st.write("**Impossible-value checks:**", pp.impossible_values(df))
        with st.expander("Missing values per column (isnull().sum() and %)"):
            st.dataframe(miss.T, use_container_width=True)
        st.subheader("Train/test split and scaling (fitted on the training split only)")
        a, b, c2 = st.columns(3)
        ts = a.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        seed = int(b.number_input("Random seed", 0, 10_000, U.SEED))
        scaling = c2.selectbox("Scaling", ["standard", "minmax", "none"])
        if st.button("Run preprocessing", type="primary"):
            try:
                data, info, (Xtr, Xte, ytr, yte) = clean_and_split(df, ts, seed)
            except ValueError as e:
                st.error(str(e)); st.stop()
            st.write(f"Duplicates removed: **{info['duplicates']:,}** ({info['rows_before']:,} → {info['rows_after']:,} rows). "
                     f"Train: {len(ytr):,} rows ({ytr.mean() * 100:.3f}% fraud) · Test: {len(yte):,} rows ({yte.mean() * 100:.3f}% fraud)")
            pre = pp.make_preprocessor(scaling).fit(Xtr)
            proc = pd.DataFrame(pre.transform(Xtr), columns=pre.get_feature_names_out(), index=Xtr.index).assign(Class=ytr.values)
            st.dataframe(proc.describe().T[["mean", "std", "min", "max"]].round(4), use_container_width=True)
            fig_out(viz.boxplots(data, pp.PCA_FEATURES[:14] + ["Amount"], "Box plots (log Amount); valid extremes are kept", log_amount=True))
            csv_button(proc.head(50_000).reset_index(), "Download processed training data (CSV, first 50,000 rows)", f"processed_train_{scaling}.csv")

elif page == "Classification":
    st.title("Classification")
    df = need_data()
    if df is not None:
        a, b, c2, d = st.columns(4)
        model = a.selectbox("Algorithm", clf.MODEL_NAMES, index=len(clf.MODEL_NAMES) - 1)
        imb = b.selectbox("Imbalance handling", clf.IMBALANCE, index=1)
        ts = c2.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        seed = int(d.number_input("Random seed", 0, 10_000, U.SEED))
        a, b, c2 = st.columns(3)
        thr = a.slider("Classification threshold", 0.05, 0.95, 0.5, 0.05)
        n_est = b.slider("n_estimators (RF / XGBoost)", 50, 500, 200, 50)
        depth = c2.slider("max_depth (DT / XGBoost)", 2, 20, 6)
        st.caption("SMOTE / undersampling are applied only inside the training pipeline; the test set keeps the real class ratio.")
        if st.button("Run classification", type="primary"):
            try:
                data, info, (Xtr, Xte, ytr, yte) = clean_and_split(df, ts, seed)
            except ValueError as e:
                st.error(str(e)); st.stop()
            params = {"n_estimators": n_est, "max_depth": depth} if model != "Logistic Regression" else {}
            if model == "Random Forest":
                params = {"n_estimators": n_est}
            with st.spinner(f"Training {model} ({imb}) on {len(ytr):,} transactions…"):
                pipe, proba, m = clf.fit_evaluate(model, imb, Xtr, ytr, Xte, yte, threshold=thr, seed=seed, **params)
            metric_cards(m)
            st.caption(f"Training time {m['fit_seconds']:.1f}s · test set {len(yte):,} transactions with {int(yte.sum())} frauds · "
                       "accuracy alone is misleading (predicting all legitimate ≈ 99.8%).")
            x, y2 = st.columns(2)
            with x:
                fig_out(confusion_fig(m, f"{model} — threshold {thr:.2f}"))
            with y2:
                fig_out(ev.plot_roc_pr({model: (yte, proba)}, viz.MODEL_COLORS))
            st.subheader("Precision / recall at different thresholds")
            st.dataframe(ev.threshold_table(yte, proba).round(4), use_container_width=True, hide_index=True)
            preds = clf.predictions_table(Xte, yte, proba, thr)
            st.subheader("Predictions (highest fraud probability first)")
            st.dataframe(preds.sort_values("fraud_probability", ascending=False).head(500), use_container_width=True)
            c1, c2b = st.columns(2)
            with c1:
                csv_button(preds.reset_index(), "Download prediction results (CSV)", "prediction_results.csv")
            with c2b:
                csv_button(pd.DataFrame([m]), "Download evaluation results (CSV)", "evaluation_results.csv")

elif page in ("Outlier Detection", "Anomaly Detection"):
    st.title(page)
    st.caption("Unsupervised: detectors are fitted on training features WITHOUT the Class label. Labels are compared only afterwards. "
               "A flagged transaction is *suspicious / unusual*, not necessarily fraudulent.")
    df = need_data()
    if df is not None:
        if page == "Outlier Detection":
            a, b = st.columns(2)
            method = a.selectbox("Method", ["Standard Deviation", "IQR", "Z-Score"])
            defaults = {"Standard Deviation": (8.41, "Standard-deviation threshold k (score > k)"),
                        "IQR": (15.79, "IQR multiplier k (beyond Q1/Q3 by k·IQR)"),
                        "Z-Score": (22.42, "Robust z-score threshold")}
            thr = b.number_input(defaults[method][1], 0.5, 100.0, defaults[method][0], 0.5,
                                 help="Defaults flag ~1% of training transactions (chosen without labels).")
            det = od.make_detector(method)
            od.set_threshold(det, thr)
        else:
            a, b, c2 = st.columns(3)
            method = a.selectbox("Method", ["Isolation Forest", "Local Outlier Factor"])
            cont = b.number_input("Contamination (expected anomaly share)", 0.0005, 0.1, 0.002, 0.0005, format="%.4f")
            n_est = c2.slider("Number of estimators (Isolation Forest)", 50, 500, 200, 50)
            det = (od.IsolationForestDetector(contamination=cont, n_estimators=n_est) if method == "Isolation Forest"
                   else od.LOFDetector(contamination=cont, sample=20000))
            thr = 0.0
        if st.button("Run detection", type="primary"):
            data, info, (Xtr, Xte, ytr, yte) = clean_and_split(df, 0.2, U.SEED)
            with st.spinner(f"Fitting {method} on {len(Xtr):,} training transactions (no labels)…"):
                det.fit(Xtr)
                s, f = det.score(Xte), det.predict(Xte)
            m = ev.binary_metrics(yte, f, s)
            c = st.columns(6)
            c[0].metric("Flagged (test)", f"{int(f.sum()):,}"); c[1].metric("Flagged %", f"{f.mean() * 100:.3f}%")
            c[2].metric("Precision vs fraud", f"{m['precision']:.3f}"); c[3].metric("Recall vs fraud", f"{m['recall']:.3f}")
            c[4].metric("F1 vs fraud", f"{m['f1']:.3f}"); c[5].metric("ROC-AUC of score", f"{m['roc_auc']:.3f}")
            x, y2 = st.columns(2)
            with x:
                fig_out(viz.score_histogram(s, yte, thr, f"{method}: score distribution with threshold", "score"))
            with y2:
                legit = (f == 0)
                fig, ax = plt.subplots(figsize=(7, 5))
                idx = np.random.default_rng(0).choice(np.where(legit)[0], size=min(8000, legit.sum()), replace=False)
                ax.scatter(Xte["V14"].iloc[idx], Xte["V17"].iloc[idx], s=3, alpha=0.3, color=U.GREY, label="Normal (sample)")
                ax.scatter(Xte["V14"][f == 1], Xte["V17"][f == 1], s=10, alpha=0.8, color=U.ORANGE, label="Suspicious (flagged)")
                ax.set(xlabel="V14", ylabel="V17", title="Test transactions coloured by detection result"); ax.legend()
                fig_out(fig)
            fig_out(confusion_fig(m, f"{method} flags vs actual fraud (post-hoc)"))
            top = det.per_feature(Xte).idxmax(axis=1).to_numpy() if hasattr(det, "per_feature") else None
            tab = od.flagged_table(Xte, yte, s, f, top)
            st.dataframe(tab.head(500), use_container_width=True)
            csv_button(tab.reset_index(), "Download anomaly results (CSV)", f"{method.replace(' ', '_').lower()}_results.csv")

elif page == "Clustering":
    st.title("Clustering")
    st.caption("Unsupervised: Class is excluded from the inputs; fraud rates per cluster are shown only afterwards.")
    df = need_data()
    if df is not None:
        a, b, c2, d = st.columns(4)
        method = a.selectbox("Algorithm", ["K-Means", "Hierarchical"])
        k = b.slider("Number of clusters (k)", 2, 10, 3)
        link = c2.selectbox("Linkage (hierarchical)", ["ward", "complete", "average", "single"], disabled=method == "K-Means")
        n = d.number_input("Sample size", 1000, 100_000 if method == "K-Means" else 15_000, 20_000 if method == "K-Means" else 5000, 1000)
        elbow = st.checkbox("Also compute the elbow curve (K-Means, k = 2..10)", value=method == "K-Means")
        if st.button("Run clustering", type="primary"):
            data = pp.arrange(pp.remove_duplicates(df)[0])
            samp = data.sample(min(int(n), len(data)), random_state=U.SEED)
            F = cl.cluster_frame(samp)
            Z, _ = cl.scale(F, "standard")
            with st.spinner("Clustering…"):
                model = cl.run_kmeans(Z, k) if method == "K-Means" else cl.run_hierarchical(Z, k, link)
            labels = model.labels_
            s = cl.cluster_scores(Z, labels)
            c = st.columns(3)
            c[0].metric("SSE (within-cluster)", f"{s['sse']:,.0f}"); c[1].metric("Silhouette", f"{s['silhouette']:.4f}")
            c[2].metric("Davies-Bouldin", f"{s['davies_bouldin']:.4f}")
            st.write("Cluster sizes:", s["sizes"])
            P, evr = cl.pca_2d(Z)
            fig_out(viz.cluster_pca(P, labels, evr, f"{method} (k={k}) — PCA 2-D projection", samp[U.TARGET]))
            if elbow and method == "K-Means":
                sw = cl.kmeans_sweep(Z, range(2, 11), sil_sample=5000)
                fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
                axes[0].plot(sw.k, sw.sse_inertia, marker="o", color=U.BLUE); axes[0].set(title="Elbow (SSE)", xlabel="k")
                axes[1].plot(sw.k, sw.silhouette_sample, marker="o", color=U.ORANGE); axes[1].set(title="Silhouette", xlabel="k")
                fig_out(fig)
            prof = cl.profile(F, labels, samp[U.TARGET])
            st.subheader("Cluster profiles (fraud rate joined after clustering)")
            st.dataframe(prof.round(3), use_container_width=True)
            out = samp[["Time", "Amount"]].assign(cluster=labels, true_class_post_hoc=samp[U.TARGET].values)
            csv_button(out.reset_index(), "Download clustering results (CSV)", "clustering_results.csv")

elif page == "Association Rules":
    st.title("Association Rules (Apriori)")
    st.caption("Items: Amount quintile, period of the elapsed day, day 1/2, amount above the 99th percentile, Isolation-Forest flag. "
               "Class is not an item; V1..V28 are excluded because they are anonymised.")
    df = need_data()
    if df is not None:
        a, b, c2, d = st.columns(4)
        sup = a.slider("Minimum support", 0.001, 0.3, 0.01, 0.001, format="%.3f")
        conf = b.slider("Minimum confidence", 0.05, 1.0, 0.3, 0.05)
        maxr = c2.number_input("Maximum number of rules", 5, 500, 30, 5)
        use_iso = d.checkbox("Include Isolation-Forest flag item", value=True)
        if st.button("Run Apriori", type="primary"):
            data, info, (Xtr, Xte, ytr, yte) = clean_and_split(df, 0.2, U.SEED)
            flag = od.IsolationForestDetector().fit(Xtr).predict(Xtr) if use_iso else None
            basket = ar.build_basket(Xtr, ar.fit_amount_edges(Xtr["Amount"]), float(Xtr["Amount"].quantile(0.99)), flag)
            itemsets, rules = ar.mine_rules(basket, sup, conf, 3, int(maxr))
            c = st.columns(3)
            c[0].metric("Transactions", f"{len(basket):,}"); c[1].metric("Frequent itemsets", len(itemsets)); c[2].metric("Rules", len(rules))
            if rules.empty:
                st.warning("No rules at these thresholds — lower the minimum support or confidence.")
            else:
                st.dataframe(rules.round(4), use_container_width=True, hide_index=True)
                top = rules.head(15).iloc[::-1]
                fig, ax = plt.subplots(figsize=(10, 0.4 * len(top) + 1.5))
                ax.barh([f"{x} -> {y}" for x, y in zip(top.antecedents, top.consequents)], top.lift, color=U.BLUE)
                ax.set(xlabel="lift", title="Top rules by lift"); fig_out(fig)
                fig, ax = plt.subplots(figsize=(7, 4.5))
                scs = ax.scatter(rules.support, rules.confidence, c=rules.lift, cmap="Blues", s=40, edgecolor="grey")
                fig.colorbar(scs, label="lift"); ax.set(xlabel="support", ylabel="confidence", title="Support vs confidence"); fig_out(fig)
                csv_button(rules, "Download association rules (CSV)", "association_rules.csv")
            with st.expander("Frequent itemsets"):
                st.dataframe(itemsets.round(4), use_container_width=True, hide_index=True)

elif page == "Model Comparison":
    st.title("Model Comparison (saved experiment results)")
    tabs = {"Classification": "classification_comparison.csv", "Imbalance strategies": "imbalance_comparison.csv",
            "Cross-validation (PR-AUC)": "classification_cv_pr_auc.csv", "Outlier & anomaly methods": "outlier_anomaly_comparison.csv",
            "Clustering": "clustering_comparison.csv", "Scaling": "scaling_comparison.csv", "Association rules": "apriori_rules.csv"}
    found = False
    for title, f in tabs.items():
        p = U.TABLE_DIR / f
        if p.exists():
            found = True
            st.subheader(title)
            t = pd.read_csv(p, keep_default_na=False, na_values=[""])
            st.dataframe(t.round(4), use_container_width=True, hide_index=True)
            csv_button(t, f"Download {f}", f)
    for f in ("17_classifier_roc_pr.png", "18_classifier_metric_bars.png", "16_confusion_matrices.png", "14_outlier_roc_pr.png",
              "15_outlier_comparison_bars.png", "25_apriori_top_rules.png"):
        if (U.FIG_DIR / f).exists():
            st.image(str(U.FIG_DIR / f), use_container_width=True)
    if not found:
        st.info("Run the notebook to generate the comparison tables.")

else:
    st.title("About Project")
    st.markdown(f"""
**Credit Card Fraud Detection Using Data Mining Techniques** — Data Mining course project.

* **Dataset:** Credit Card Fraud Detection (ULB Machine Learning Group), [Kaggle]({SOURCE_KAGGLE});
  file used: public mirror `{SOURCE_MIRROR}` (verified: 284,807 rows, 31 columns, 492 frauds). License: Open Database License (DbCL v1.0).
* **Techniques:** statistical outlier detection (SD, IQR, Z-score), anomaly detection (Isolation Forest, LOF), classification
  (Logistic Regression, Decision Tree, Random Forest, XGBoost) with class weights / SMOTE / undersampling, clustering (K-Means,
  agglomerative), association rules (Apriori).
* **Leakage safeguards:** duplicates removed before the split, stratified split, preprocessing and resampling fitted on training data only,
  `Class` never used by unsupervised methods.
* **Limitations:** anonymised PCA features, two days of 2013 data, no merchant/customer context; outputs are predictions for study
  purposes and are not validated for financial decisions.
""")
