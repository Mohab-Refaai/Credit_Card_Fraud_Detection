"""Loading and validating the Credit Card Fraud Detection dataset (ULB / Kaggle mlg-ulb/creditcardfraud)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .utils import RAW_CSV, TARGET

EXPECTED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", TARGET]
EXPECTED_ROWS = 284_807
EXPECTED_FRAUD = 492
SOURCE_KAGGLE = "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
SOURCE_MIRROR = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


class SchemaError(ValueError):
    """Raised when a CSV does not have the credit-card dataset schema."""


def validate_schema(df: pd.DataFrame, strict_size: bool = False) -> dict:
    """Check columns, types and target values. strict_size also checks the original row / fraud counts."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"Missing required columns: {missing[:8]}{'...' if len(missing) > 8 else ''}")
    non_numeric = [c for c in EXPECTED_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise SchemaError(f"Non-numeric values in columns: {non_numeric[:8]}")
    bad_target = set(pd.unique(df[TARGET].dropna())) - {0, 1}
    if bad_target:
        raise SchemaError(f"Target column 'Class' must contain only 0/1, found {sorted(bad_target)[:5]}")
    info = {"rows": int(len(df)), "columns": int(df.shape[1]), "fraud": int((df[TARGET] == 1).sum()),
            "legitimate": int((df[TARGET] == 0).sum())}
    if strict_size and (info["rows"] != EXPECTED_ROWS or info["fraud"] != EXPECTED_FRAUD):
        raise SchemaError(f"Expected {EXPECTED_ROWS} rows / {EXPECTED_FRAUD} frauds, got {info['rows']} / {info['fraud']}")
    return info


def load_dataset(path: str | Path | None = None, strict_size: bool = False) -> pd.DataFrame:
    """Load the CSV, normalise column names (strip whitespace) and validate the schema."""
    path = Path(path) if path else RAW_CSV
    if not path.exists() and path == RAW_CSV:
        download_dataset(path)          # e.g. on Streamlit Cloud, where the 144 MB CSV is not in the repository
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download creditcard.csv from {SOURCE_KAGGLE} (or the public mirror "
            f"{SOURCE_MIRROR}) into data/raw/.")
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    validate_schema(df, strict_size=strict_size)
    return df


def download_dataset(path: Path = RAW_CSV) -> bool:
    """Download the public mirror once (144 MB) and keep it only if it passes the full schema/size validation."""
    import urllib.request

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(SOURCE_MIRROR, tmp)
        validate_schema(pd.read_csv(tmp), strict_size=True)
        tmp.replace(path)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        return False


def load_uploaded(file_like) -> pd.DataFrame:
    """Load an uploaded CSV (Streamlit UploadedFile or buffer); raises SchemaError / ValueError on bad input."""
    try:
        df = pd.read_csv(file_like)
    except Exception as e:  # pandas raises many parser errors
        raise ValueError(f"Could not read the file as CSV: {e}") from e
    df.columns = [str(c).strip() for c in df.columns]
    validate_schema(df)
    return df
