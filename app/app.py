"""Credit Card Fraud Detection — Streamlit app (simple version).

Run from the project root:  streamlit run app/app.py
Pages: Start · Check Transactions · Train a Model · Unusual Transactions · Groups · Patterns · Results · About.
Wording is 'Predicted Fraud' / 'Suspicious' — the app never claims a transaction is certainly fraudulent.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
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
from src.data_loader import SOURCE_KAGGLE, SchemaError, load_dataset, load_uploaded  # noqa: E402

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")
U.setup_style()
DEMO_CSV = ROOT / "data" / "sample" / "demo_transactions.csv"
PAGES = ["🏠 Start", "🔎 Check Transactions", "🧠 Train a Model", "⚠️ Unusual Transactions", "🧩 Groups (Clustering)",
         "🔗 Patterns (Apriori)", "📊 Results", "ℹ️ About"]

st.markdown("""<style>
.block-container {padding-top: 1.5rem; max-width: 1250px;}
div[data-testid="stMetricValue"] {font-size: 1.6rem;}
.hint {color:#555; font-size:0.92rem; margin-bottom:0.6rem;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------------------------------------ helpers
@st.cache_data(show_spinner="Loading the full dataset (first time on a server it is downloaded, ~1 min)…")
def full_dataset() -> pd.DataFrame:
    return load_dataset()


@st.cache_resource
def saved_model():
    p = U.MODEL_DIR / "best_classifier.joblib"
    return joblib.load(p) if p.exists() else None


def saved_threshold() -> tuple[str, float]:
    r = U.load_json("classification_results.json") or {}
    return r.get("best_model", "XGBoost"), float(r.get("tuned_threshold", 0.5))


def hint(text: str):
    st.markdown(f"<div class='hint'>{text}</div>", unsafe_allow_html=True)


def data() -> pd.DataFrame | None:
    df = st.session_state.get("df")
    if df is None:
        st.warning("No data loaded yet. Go to **🏠 Start** and load or drag in a CSV file.")
    return df


def has_labels(df) -> bool:
    return U.TARGET in df.columns and df[U.TARGET].nunique() == 2


def show_fig(fig):
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def download(df: pd.DataFrame, label: str, name: str):
    st.download_button(f"⬇️ {label}", df.to_csv(index=False).encode(), file_name=name, mime="text/csv")


def metric_row(m: dict):
    c = st.columns(5)
    c[0].metric("Accuracy", f"{m['accuracy']:.4f}")
    c[1].metric("Precision (fraud)", f"{m['precision']:.3f}", help="Of the transactions flagged as fraud, the share that really were fraud.")
    c[2].metric("Recall (fraud)", f"{m['recall']:.3f}", help="Of the real frauds, the share the model caught.")
    c[3].metric("F1 (fraud)", f"{m['f1']:.3f}", help="Balance of precision and recall.")
    c[4].metric("PR-AUC", f"{m.get('pr_auc', float('nan')):.3f}", help="Area under the precision-recall curve; best single score for rare fraud.")


def confusion(m: dict, title: str):
    fig, ax = plt.subplots(figsize=(5, 3.8))
    ev.plot_confusion(ax, np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]]), title)
    return fig


def set_data(df: pd.DataFrame, name: str):
    st.session_state["df"], st.session_state["df_name"] = df, name
    for k in [k for k in st.session_state if k.startswith("res_")]:
        del st.session_state[k]


# ------------------------------------------------------------------------------------------------ sidebar
st.sidebar.title("💳 Fraud Detection")
page = st.sidebar.radio("Pages", PAGES, label_visibility="collapsed")
st.sidebar.divider()
df_s = st.session_state.get("df")
if df_s is None:
    st.sidebar.info("No data loaded")
else:
    st.sidebar.success(f"**{st.session_state['df_name']}**\n\n{len(df_s):,} transactions"
                       + (f" · {int(df_s[U.TARGET].sum()):,} labelled fraud" if U.TARGET in df_s else ""))
st.sidebar.caption("Results are model predictions for study purposes, not confirmed fraud.")


# ------------------------------------------------------------------------------------------------ pages
if page == "🏠 Start":
    st.title("Credit Card Fraud Detection")
    st.write("Find suspicious credit-card transactions with data-mining methods. **Step 1:** load data. "
             "**Step 2:** pick a page on the left.")
    a, b = st.columns(2)
    with a:
        st.subheader("Option A — ready data")
        if st.button("📂 Load demo file (1,095 transactions)", use_container_width=True, disabled=not DEMO_CSV.exists()):
            set_data(pd.read_csv(DEMO_CSV), "demo_transactions.csv")
            st.rerun()          # refresh the sidebar status
        hint("Small file from the test part of the data (never used for training): 1,000 legitimate + 95 fraud transactions. Fast.")
        if st.button("🗄️ Load full dataset (284,807 transactions)", use_container_width=True):
            try:
                set_data(full_dataset(), "creditcard.csv (full)")
            except FileNotFoundError as e:
                st.error(str(e))
            else:
                st.rerun()
        hint("The complete Kaggle dataset. Needed for training models on all data.")
    with b:
        st.subheader("Option B — your file")
        up = st.file_uploader("Drag and drop a CSV here", type=["csv"],
                              help="Columns: Time, V1…V28, Amount and (optional) Class. Max 200 MB.")
        hint("The file needs the same columns as the dataset. <b>Class</b> (0 = legitimate, 1 = fraud) is optional: "
             "with it the app also shows how accurate the results are.")
        if up is not None and st.session_state.get("upload_name") != up.name:
            try:
                set_data(load_uploaded(up), up.name)
                st.session_state["upload_name"] = up.name
            except (SchemaError, ValueError) as e:
                st.error(f"This file cannot be used: {e}")
            else:
                st.rerun()
    df = st.session_state.get("df")
    if df is not None:
        st.divider()
        st.subheader(f"Loaded: {st.session_state['df_name']}")
        c = st.columns(4)
        c[0].metric("Transactions", f"{len(df):,}")
        c[1].metric("Columns", df.shape[1])
        if U.TARGET in df:
            c[2].metric("Fraud (labelled)", f"{int(df[U.TARGET].sum()):,}")
            c[3].metric("Fraud share", f"{df[U.TARGET].mean() * 100:.3f}%")
        with st.expander("👀 Preview the data"):
            st.dataframe(df.head(20), use_container_width=True)
        with st.expander("🧹 Data quality and preprocessing"):
            miss = int(df.isnull().sum().sum())
            dups = int(df.duplicated().sum())
            q = st.columns(3)
            q[0].metric("Missing values", miss)
            q[1].metric("Duplicate rows", dups)
            q[2].metric("Text columns", len(pp.text_columns(df)))
            st.write("Impossible values:", pp.impossible_values(df) if U.TARGET in df else "— (needs the Class column)")
            hint("Duplicates are removed and missing values filled with the median before modelling. Valid extreme values are kept.")
            clean = df.drop_duplicates()
            download(clean, "Download cleaned data (duplicates removed)", "cleaned_transactions.csv")

elif page == "🔎 Check Transactions":
    st.title("Check Transactions")
    hint("Uses the trained model (XGBoost, trained once on 80% of the full data) to give every transaction a fraud probability. "
         "Nothing is retrained here.")
    df = data()
    model = saved_model()
    name, t_default = saved_threshold()
    if model is None:
        st.error("Trained model not found (outputs/models/best_classifier.joblib). Run the notebook first.")
    elif df is not None:
        thr = st.slider("Alert threshold", 0.05, 0.95, round(t_default, 2), 0.01,
                        help="A transaction is marked 'Predicted Fraud' when its fraud probability is at or above this value. "
                             "Lower = catch more fraud but more false alarms.")
        if st.button("▶️ Check transactions", type="primary"):
            X = df[pp.FEATURES]
            proba = model.predict_proba(X)[:, 1]
            out = df[["Time", "Amount"]].copy()
            out["fraud_probability"] = proba.round(4)
            out["result"] = np.where(proba >= thr, "🚩 Predicted Fraud", "✅ Looks legitimate")
            if U.TARGET in df:
                out["actual (Class)"] = df[U.TARGET].map({0: "legitimate", 1: "fraud"})
            st.session_state["res_check"] = (out, proba, thr)
        if "res_check" in st.session_state:
            out, proba, thr = st.session_state["res_check"]
            flagged = int((proba >= thr).sum())
            c = st.columns(3)
            c[0].metric("Transactions checked", f"{len(out):,}")
            c[1].metric("🚩 Predicted Fraud", f"{flagged:,}")
            c[2].metric("Share flagged", f"{flagged / len(out) * 100:.2f}%")
            if has_labels(df):
                m = ev.binary_metrics(df[U.TARGET], (proba >= thr).astype(int), proba)
                st.subheader("How good were the predictions?")
                hint("Compared with the real labels in your file (Class column).")
                metric_row(m)
                a, b = st.columns(2)
                with a:
                    show_fig(confusion(m, f"Results at threshold {thr:.2f}"))
                with b:
                    fig, ax = plt.subplots(figsize=(6, 3.8))
                    y = df[U.TARGET].to_numpy()
                    ax.hist(proba[y == 0], bins=np.linspace(0, 1, 41), color=U.BLUE, alpha=0.6, label="actually legitimate", log=True)
                    ax.hist(proba[y == 1], bins=np.linspace(0, 1, 41), color=U.ORANGE, alpha=0.8, label="actually fraud", log=True)
                    ax.axvline(thr, color="black", ls="--", label="threshold")
                    ax.set(xlabel="fraud probability", ylabel="transactions (log)", title="Fraud probability by actual class")
                    ax.legend(fontsize=8)
                    show_fig(fig)
            st.subheader("Results (highest probability first)")
            st.dataframe(out.sort_values("fraud_probability", ascending=False), use_container_width=True, height=350)
            download(out, "Download results", "checked_transactions.csv")

elif page == "🧠 Train a Model":
    st.title("Train a Model")
    hint("Trains a model on part of the loaded data and tests it on the rest (stratified split; the test part keeps the real fraud rate).")
    df = data()
    if df is not None and not has_labels(df):
        st.error("Training needs the Class column with both legitimate and fraud transactions.")
    elif df is not None:
        a, b, c = st.columns(3)
        model = a.selectbox("Algorithm", clf.MODEL_NAMES, index=len(clf.MODEL_NAMES) - 1)
        imb = b.selectbox("Handle rare fraud by", clf.IMBALANCE, index=1,
                          help="None · Class weights (fraud counts more) · SMOTE (synthetic frauds, training data only) · Random undersampling.")
        ts = c.slider("Test size", 0.1, 0.4, 0.2, 0.05, help="Share of the data kept aside for testing.")
        thr = st.slider("Alert threshold", 0.05, 0.95, 0.5, 0.05)
        with st.expander("Advanced"):
            seed = int(st.number_input("Random seed", 0, 10_000, U.SEED))
        if st.button("▶️ Train and test", type="primary"):
            try:
                d = pp.arrange(pp.remove_duplicates(df)[0])
                Xtr, Xte, ytr, yte = pp.split(d, test_size=ts, seed=seed)
            except ValueError as e:
                st.error(f"Cannot split this data: {e}")
                st.stop()
            with st.spinner(f"Training {model} on {len(ytr):,} transactions…"):
                pipe, proba, m = clf.fit_evaluate(model, imb, Xtr, ytr, Xte, yte, threshold=thr, seed=seed)
                ptr = pipe.predict_proba(Xtr)[:, 1]
                mtr = ev.binary_metrics(ytr, (ptr >= thr).astype(int), ptr)
            st.session_state["res_train"] = (model, imb, thr, m, mtr, yte, proba, clf.predictions_table(Xte, yte, proba, thr))
        if "res_train" in st.session_state:
            model, imb, thr, m, mtr, yte, proba, preds = st.session_state["res_train"]
            st.subheader(f"Test results — {model} ({imb})")
            metric_row(m)
            st.caption(f"Training data scores: precision {mtr['precision']:.3f} · recall {mtr['recall']:.3f} · PR-AUC {mtr['pr_auc']:.3f} "
                       "(shown for comparison with the test scores).")
            a, b = st.columns(2)
            with a:
                show_fig(confusion(m, f"{model}, threshold {thr:.2f}"))
            with b:
                show_fig(ev.plot_roc_pr({model: (yte, proba)}, viz.MODEL_COLORS))
            st.subheader("Test predictions (highest fraud probability first)")
            st.dataframe(preds.sort_values("fraud_probability", ascending=False).head(500), use_container_width=True, height=300)
            download(preds.reset_index(), "Download predictions", "predictions.csv")
            download(pd.DataFrame([{**m, "model": model, "imbalance": imb}]), "Download evaluation", "evaluation.csv")

elif page == "⚠️ Unusual Transactions":
    st.title("Unusual Transactions")
    hint("Finds transactions that look statistically unusual — <b>without</b> using the fraud labels. "
         "Unusual does not always mean fraud; if your file has a Class column, the app shows how many flagged ones were fraud.")
    df = data()
    if df is not None:
        a, b = st.columns(2)
        method = a.selectbox("Method", ["Standard Deviation", "IQR", "Z-Score", "Isolation Forest"],
                             help="SD: distance from the mean · IQR: distance outside the middle 50% · "
                                  "Z-Score: robust distance from the median · Isolation Forest: machine-learning anomaly detector.")
        pct = b.slider("Flag the most unusual … % of transactions", 0.1, 5.0, 1.0, 0.1)
        if st.button("▶️ Find unusual transactions", type="primary"):
            d = pp.arrange(pp.remove_duplicates(df if U.TARGET in df else df.assign(Class=0))[0])
            det = (od.IsolationForestDetector(contamination=pct / 100) if method == "Isolation Forest" else od.make_detector(method))
            with st.spinner("Scoring transactions…"):
                det.fit(d[pp.FEATURES])
                s = det.score(d[pp.FEATURES])
                thr = float(np.quantile(s, 1 - pct / 100))
                f = (s > thr).astype(int)
            st.session_state["res_out"] = (method, d, s, f, thr)
        if "res_out" in st.session_state:
            method, d, s, f, thr = st.session_state["res_out"]
            c = st.columns(3)
            c[0].metric("Flagged as suspicious", f"{int(f.sum()):,}")
            c[1].metric("Share flagged", f"{f.mean() * 100:.2f}%")
            c[2].metric("Score threshold", f"{thr:.2f}")
            labelled = has_labels(df)
            if labelled:
                m = ev.binary_metrics(d[U.TARGET], f, s)
                c = st.columns(4)
                c[0].metric("Flagged that were fraud", f"{m['tp']:,}")
                c[1].metric("Precision", f"{m['precision']:.3f}")
                c[2].metric("Recall", f"{m['recall']:.3f}")
                c[3].metric("ROC-AUC of score", f"{m['roc_auc']:.3f}")
            a, b = st.columns(2)
            with a:
                show_fig(viz.score_histogram(s, d[U.TARGET] if labelled else np.zeros(len(s)), thr,
                                             f"{method}: unusualness score", "score"))
            with b:
                fig, ax = plt.subplots(figsize=(6.5, 4.5))
                idx = np.where(f == 0)[0]
                idx = np.random.default_rng(0).choice(idx, size=min(6000, len(idx)), replace=False)
                ax.scatter(d["V14"].iloc[idx], d["V17"].iloc[idx], s=4, alpha=0.3, color=U.GREY, label="normal")
                ax.scatter(d["V14"][f == 1], d["V17"][f == 1], s=12, color=U.ORANGE, label="suspicious")
                ax.set(xlabel="V14", ylabel="V17", title="Suspicious vs normal transactions"); ax.legend()
                show_fig(fig)
            tab = d[["Time", "Amount"]].assign(score=np.round(s, 3), result=np.where(f == 1, "⚠️ Suspicious", "normal"))
            if labelled:
                tab["actual (Class)"] = d[U.TARGET].map({0: "legitimate", 1: "fraud"})
            st.dataframe(tab.sort_values("score", ascending=False), use_container_width=True, height=320)
            download(tab, "Download results", "unusual_transactions.csv")

elif page == "🧩 Groups (Clustering)":
    st.title("Groups of Similar Transactions")
    hint("Splits transactions into groups with similar values (labels are not used). Then shows the fraud share of each group.")
    df = data()
    if df is not None:
        a, b, c = st.columns(3)
        method = a.selectbox("Method", ["K-Means", "Hierarchical"])
        k = b.slider("Number of groups (k)", 2, 8, 4)
        n = c.select_slider("Transactions to use", [1000, 2000, 5000, 10000, 20000], value=5000,
                            help="A random sample keeps it fast (hierarchical clustering is slow on big data).")
        if st.button("▶️ Make groups", type="primary"):
            d = pp.arrange(pp.remove_duplicates(df if U.TARGET in df else df.assign(Class=0))[0])
            samp = d.sample(min(n, len(d)), random_state=U.SEED)
            F = cl.cluster_frame(samp)
            Z, _ = cl.scale(F, "standard")
            labels = (cl.run_kmeans(Z, k) if method == "K-Means" else cl.run_hierarchical(Z, k, "ward")).labels_
            st.session_state["res_clu"] = (method, k, samp, F, Z, labels)
        if "res_clu" in st.session_state:
            method, k, samp, F, Z, labels = st.session_state["res_clu"]
            s = cl.cluster_scores(Z, labels)
            c = st.columns(3)
            c[0].metric("SSE (lower = tighter groups)", f"{s['sse']:,.0f}")
            c[1].metric("Silhouette (−1 … 1, higher = clearer)", f"{s['silhouette']:.3f}")
            c[2].metric("Group sizes", " · ".join(map(str, s["sizes"])))
            P, evr = cl.pca_2d(Z)
            show_fig(viz.cluster_pca(P, labels, evr, f"{method}: {k} groups (2-D view)", samp[U.TARGET] if has_labels(df) else None))
            prof = cl.profile(F, labels, samp[U.TARGET] if has_labels(df) else None)
            st.subheader("What each group looks like")
            st.dataframe(prof.round(2), use_container_width=True)
            download(samp[["Time", "Amount"]].assign(group=labels).reset_index(), "Download groups", "groups.csv")

elif page == "🔗 Patterns (Apriori)":
    st.title("Patterns (Association Rules)")
    hint("Finds characteristics that often appear together, e.g. <i>very low amount + day 1 → evening</i>. "
         "Uses amount size, time of day, day and an unusual-amount flag — not the fraud label.")
    df = data()
    if df is not None:
        a, b, c = st.columns(3)
        sup = a.slider("Minimum support", 0.005, 0.2, 0.01, 0.005, help="How often the pattern must appear (share of transactions).")
        conf = b.slider("Minimum confidence", 0.1, 1.0, 0.3, 0.05, help="How often the right side follows the left side.")
        top = c.slider("Show top … rules", 5, 50, 15)
        if st.button("▶️ Find patterns", type="primary"):
            d = pp.arrange(pp.remove_duplicates(df if U.TARGET in df else df.assign(Class=0))[0])
            basket = ar.build_basket(d, ar.fit_amount_edges(d["Amount"]), float(d["Amount"].quantile(0.99)))
            itemsets, rules = ar.mine_rules(basket, sup, conf, 3, top)
            st.session_state["res_ap"] = (itemsets, rules)
        if "res_ap" in st.session_state:
            itemsets, rules = st.session_state["res_ap"]
            c = st.columns(2)
            c[0].metric("Frequent item groups", len(itemsets))
            c[1].metric("Rules found", len(rules))
            if rules.empty:
                st.warning("No rules found — lower the minimum support or confidence.")
            else:
                hint("<b>Lift</b> > 1 means the items appear together more often than by chance.")
                st.dataframe(rules[["antecedents", "consequents", "support", "confidence", "lift"]].round(3), use_container_width=True, hide_index=True)
                t = rules.head(15).iloc[::-1]
                fig, ax = plt.subplots(figsize=(9, 0.38 * len(t) + 1.2))
                ax.barh([f"{x} → {y}" for x, y in zip(t.antecedents, t.consequents)], t.lift, color=U.BLUE)
                ax.set(xlabel="lift", title="Top rules by lift")
                show_fig(fig)
                download(rules, "Download rules", "association_rules.csv")

elif page == "📊 Results":
    st.title("Saved Results")
    hint("Results of the full experiment (notebook) on the complete dataset.")
    files = {"Classifiers (test set)": "classification_comparison.csv", "Training vs test scores": "train_vs_test.csv",
             "Unusual-transaction methods": "outlier_anomaly_comparison.csv", "Clustering": "clustering_comparison.csv",
             "Association rules": "apriori_rules.csv"}
    for title, f in files.items():
        p = U.TABLE_DIR / f
        if p.exists():
            with st.expander(title, expanded=title.startswith("Classifiers")):
                t = pd.read_csv(p, keep_default_na=False, na_values=[""])
                st.dataframe(t.round(4), use_container_width=True, hide_index=True)
                download(t, "Download", f)
    for f in ("17_classifier_roc_pr.png", "16_confusion_matrices.png"):
        if (U.FIG_DIR / f).exists():
            st.image(str(U.FIG_DIR / f), use_container_width=True)

else:
    st.title("About")
    st.markdown(f"""
**Credit Card Fraud Detection Using Data Mining Techniques** — Data Mining course project.

* **Data:** 284,807 card transactions from two days in September 2013 (ULB, [Kaggle]({SOURCE_KAGGLE})); 492 frauds (0.17%).
  V1–V28 are anonymised features; Time = seconds since the first transaction; Amount = transaction amount.
* **Methods:** fraud prediction (Logistic Regression, Decision Tree, Random Forest, XGBoost), unusual transactions
  (Standard Deviation, IQR, Z-Score, Isolation Forest), groups (K-Means, hierarchical), patterns (Apriori).
* **Important:** results are predictions for study purposes. "Suspicious" or "Predicted Fraud" does not mean confirmed fraud.
""")
