"""Data loading for the UCI 'Default of Credit Card Clients' dataset (Taiwan, 2005).

Source: UCI ML Repository, mirrored on OpenML (data_id=42477). 30,000 rows, 23 features.
The raw OpenML columns are anonymous (x1..x23); we rename them to the documented UCI names.
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW = DATA_DIR / "raw.csv"

COLUMNS = (
    ["limit_bal", "sex", "education", "marriage", "age"]
    + ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
    + [f"bill_amt{i}" for i in range(1, 7)]
    + [f"pay_amt{i}" for i in range(1, 7)]
)
TARGET = "default"
SENSITIVE = "sex"  # excluded from model features, used only for the fairness audit


def load_raw() -> pd.DataFrame:
    if not RAW.exists():
        from sklearn.datasets import fetch_openml

        DATA_DIR.mkdir(exist_ok=True)
        d = fetch_openml(data_id=42477, as_frame=True, parser="auto")
        d.data.assign(target=d.target).to_csv(RAW, index=False)
    df = pd.read_csv(RAW)
    df.columns = COLUMNS + [TARGET]
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Domain features: utilisation, repayment ratio, delay history."""
    out = df.copy()
    bills = [f"bill_amt{i}" for i in range(1, 7)]
    pays = [f"pay_amt{i}" for i in range(1, 7)]
    delays = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
    out["utilisation"] = out[bills].mean(axis=1) / out["limit_bal"].clip(lower=1)
    out["repay_ratio"] = out[pays].sum(axis=1) / out[bills].clip(lower=0).sum(axis=1).clip(lower=1)
    out["max_delay"] = out[delays].max(axis=1)
    out["n_late_months"] = (out[delays] > 0).sum(axis=1)
    return out


def model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature matrix actually given to the model (sensitive attribute removed)."""
    return add_features(df).drop(columns=[c for c in (TARGET, SENSITIVE) if c in df.columns])
