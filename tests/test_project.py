"""Validation tests: data integrity, leakage safeguards, every method runs, and the GUI pages work.
Run from the project root:  python -m pytest -q tests
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import association_rules as ar, classification as clf, clustering as cl, evaluation as ev  # noqa: E402
from src import outlier_detection as od, preprocessing as pp, utils as U  # noqa: E402
from src.data_loader import SchemaError, load_dataset, load_uploaded, validate_schema  # noqa: E402

HAS_DATA = U.RAW_CSV.exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="data/raw/creditcard.csv not present")


@pytest.fixture(scope="module")
def data():
    df = pp.arrange(pp.remove_duplicates(load_dataset())[0])
    return df


@pytest.fixture(scope="module")
def small(data):
    """Stratified 30,000-row subset (keeps all frauds proportionally) for fast method tests."""
    s, _ = pp.train_test_split(data, train_size=30000, stratify=data[U.TARGET], random_state=0)
    return pp.split(s)


@needs_data
def test_dataset_is_real_and_complete():
    df = load_dataset(strict_size=True)
    assert df.shape == (284807, 31)
    assert int(df[U.TARGET].sum()) == 492
    assert int(df.isnull().sum().sum()) == 0


def test_schema_rejects_bad_files():
    with pytest.raises(SchemaError):
        validate_schema(pd.DataFrame({"a": [1, 2]}))
    bad = pd.DataFrame({c: [0.0, 1.0] for c in ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]})
    bad["Class"] = [0, 2]
    with pytest.raises(SchemaError):
        validate_schema(bad)
    with pytest.raises(ValueError):
        load_uploaded(io.BytesIO(b"\x00\x01not,a\ncsv"))


@needs_data
def test_split_is_stratified_and_disjoint(data):
    Xtr, Xte, ytr, yte = pp.split(data)
    assert set(Xtr.index).isdisjoint(Xte.index)
    assert abs(ytr.mean() - yte.mean()) < 0.0002
    assert len(Xte) == pytest.approx(0.2 * len(data), rel=0.01)
    assert U.TARGET not in Xtr.columns


@needs_data
def test_no_duplicate_rows_across_train_and_test(data):
    Xtr, Xte, _, _ = pp.split(data)
    merged = Xtr.merge(Xte, how="inner", on=list(Xtr.columns))
    assert len(merged) == 0


@needs_data
def test_smote_only_touches_training_data(small):
    Xtr, Xte, ytr, yte = small
    pipe = clf.make_pipeline("Logistic Regression", "SMOTE")
    pipe.fit(Xtr, ytr)
    # the resampler is skipped at predict time: predictions exist for every test row and the test labels are untouched
    assert len(pipe.predict(Xte)) == len(Xte)
    Xr, yr = pipe.named_steps["resample"].fit_resample(pipe.named_steps["prep"].transform(Xtr), ytr)
    assert yr.mean() == pytest.approx(0.5) and len(yr) > len(ytr)
    assert yte.mean() < 0.01


@needs_data
def test_scaler_is_fitted_on_training_only(small):
    Xtr, Xte, _, _ = small
    pre = pp.make_preprocessor("standard").fit(Xtr)
    scaler = pre.named_transformers_["time_pca"].named_steps["scale"]
    assert np.allclose(scaler.mean_, Xtr[["Time"] + pp.PCA_FEATURES].mean().to_numpy())


@needs_data
@pytest.mark.parametrize("name", clf.MODEL_NAMES)
def test_classifiers_run(small, name):
    Xtr, Xte, ytr, yte = small
    params = {"n_estimators": 50} if name in ("Random Forest", "XGBoost") else {}
    _, proba, m = clf.fit_evaluate(name, "Class weights", Xtr, ytr, Xte, yte, **params)
    assert 0 <= proba.min() and proba.max() <= 1
    assert m["roc_auc"] > 0.8


@needs_data
@pytest.mark.parametrize("name", ["Standard Deviation", "IQR", "Z-Score", "Isolation Forest"])
def test_outlier_methods_are_unsupervised_and_run(small, name):
    Xtr, Xte, _, yte = small
    det = od.make_detector(name).fit(Xtr)          # fit signature takes no labels
    flags = det.predict(Xte)
    assert set(np.unique(flags)) <= {0, 1}
    assert ev.binary_metrics(yte, flags, det.score(Xte))["roc_auc"] > 0.7


@needs_data
def test_clustering_and_apriori_run(small):
    Xtr, _, ytr, _ = small
    Z, _ = cl.scale(cl.cluster_frame(Xtr.head(3000)))
    for model in (cl.run_kmeans(Z, 3), cl.run_hierarchical(Z, 3, "ward")):
        s = cl.cluster_scores(Z, model.labels_)
        assert len(s["sizes"]) == 3 and s["sse"] > 0
    basket = ar.build_basket(Xtr, ar.fit_amount_edges(Xtr["Amount"]), float(Xtr["Amount"].quantile(0.99)))
    assert U.TARGET not in basket.columns and basket.dtypes.eq(bool).all()
    itemsets, rules = ar.mine_rules(basket, 0.02, 0.2)
    assert len(itemsets) > 0 and {"support", "confidence", "lift"} <= set(rules.columns)


def test_metrics_are_correct():
    m = ev.binary_metrics([0, 0, 1, 1], [0, 1, 1, 0], [0.1, 0.6, 0.9, 0.4])
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert m["precision"] == m["recall"] == m["f1"] == 0.5 and m["accuracy"] == 0.5


# ------------------------------------------------------------------------------------------- GUI (Streamlit AppTest)
DEMO = ROOT / "data" / "sample" / "demo_transactions.csv"


def _app_with_demo():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=900)
    at.session_state["df"], at.session_state["df_name"] = pd.read_csv(DEMO), "demo"
    at.run()
    return at


@pytest.mark.skipif(not DEMO.exists(), reason="demo CSV missing")
@pytest.mark.parametrize("page,button", [
    ("🔎 Check Transactions", "▶️ Check transactions"), ("🧠 Train a Model", "▶️ Train and test"),
    ("⚠️ Unusual Transactions", "▶️ Find unusual transactions"), ("🧩 Groups (Clustering)", "▶️ Make groups"),
    ("🔗 Patterns (Apriori)", "▶️ Find patterns")])
def test_gui_pages_run(page, button):
    at = _app_with_demo()
    at.sidebar.radio[0].set_value(page).run()
    if page == "🧠 Train a Model":
        at.selectbox[0].set_value("Logistic Regression").run()
    next(b for b in at.button if b.label == button).click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert len(at.dataframe) >= 1


@pytest.mark.skipif(not DEMO.exists(), reason="demo CSV missing")
def test_gui_static_pages_and_demo_button():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=300)
    at.run()
    next(b for b in at.button if b.label.startswith("📂 Load demo")).click().run()
    assert len(at.session_state["df"]) == 1095
    assert any("1,095 transactions" in x.value for x in at.sidebar.success)      # sidebar shows the loaded file
    assert not any("No data loaded" in x.value for x in at.sidebar.info)
    for p in ["📊 Results", "ℹ️ About", "🏠 Start"]:
        at.sidebar.radio[0].set_value(p).run()
        assert not at.exception, (p, at.exception)


@pytest.mark.skipif(not DEMO.exists(), reason="demo CSV missing")
def test_demo_csv_is_from_test_split_only(data):
    Xtr, _, _, _ = pp.split(data)
    demo = pd.read_csv(DEMO)
    assert len(demo.merge(Xtr, on=pp.FEATURES)) == 0
