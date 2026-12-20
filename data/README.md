# Data

`raw/creditcard.csv` — Credit Card Fraud Detection dataset (Machine Learning Group, Université Libre de Bruxelles).

* Original source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (requires a Kaggle login)
* File used here: public mirror https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
* Verified identical schema and size: 284,807 rows × 31 columns (Time, V1–V28, Amount, Class), 492 frauds,
  Time 0–172,792 s, sum of Amount 25,162,590.01. SHA-256 of the file:
  `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`
* License (as published on Kaggle): Open Database License / Database Contents License (DbCL v1.0).
  Citation: Dal Pozzolo, A., Caelen, O., Johnson, R. A., Bontempi, G. (2015). *Calibrating Probability with Undersampling for
  Unbalanced Classification.* IEEE SSCI.

If `raw/creditcard.csv` is missing, download it with:

```powershell
curl -L -o data/raw/creditcard.csv https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```
or download it from Kaggle and place it in `data/raw/`. The Streamlit app also accepts an uploaded CSV with the same columns.

`processed/` — not needed to run anything: all preprocessing is done in memory inside sklearn pipelines (fitted on the
training split only). The app can export processed CSVs on demand.
