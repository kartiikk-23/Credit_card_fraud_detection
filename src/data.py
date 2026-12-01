"""Loading, de-duplication, feature engineering and chronological split."""
import numpy as np
import pandas as pd
from .config import DATA_PATH, FEATURES, V_COLS


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["row_number"] = np.arange(1, len(df) + 1)  # 1-based row index in the ORIGINAL csv (matches SQL ROW_NUMBER())
    return df


def drop_duplicates(df: pd.DataFrame):
    """Drop exact duplicate rows (all original columns). Keeps the first occurrence and its original row_number."""
    cols = [c for c in df.columns if c != "row_number"]
    dup = df.duplicated(subset=cols, keep="first")
    info = {"rows_before": int(len(df)), "duplicates_removed": int(dup.sum()),
            "fraud_duplicates_removed": int(df.loc[dup, "Class"].sum()),
            "rows_after": int((~dup).sum()), "frauds_after": int(df.loc[~dup, "Class"].sum())}
    return df.loc[~dup].copy(), info


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model features. Raw Time is NOT used (monotone, would not generalise); only hour-of-day (cyclical)."""
    X = df[V_COLS].copy()
    X["log1p_Amount"] = np.log1p(df["Amount"].clip(lower=0))
    hod = np.floor(df["Time"] / 3600) % 24
    X["hour_sin"] = np.sin(2 * np.pi * hod / 24)
    X["hour_cos"] = np.cos(2 * np.pi * hod / 24)
    return X[FEATURES]


def chrono_split(df: pd.DataFrame, train=0.6, val=0.2):
    """Sort by Time; first 60% train, next 20% validation, last 20% test."""
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    n = len(df)
    a, b = int(n * train), int(n * (train + val))
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()
