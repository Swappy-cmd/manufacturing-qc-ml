"""Dataset loading. The two datasets are always loaded and processed separately (never merged)."""
from __future__ import annotations

import pandas as pd

from .config import (PLASTIC_COLUMNS, PLASTIC_CSV, QUALITY_LABELS, SECOM_CLEAN_CSV,
                     SECOM_DATA, SECOM_LABELS)


def load_plastic_raw() -> pd.DataFrame:
    """Raw Plastic Road Lens CSV exactly as published (semicolon-separated)."""
    return pd.read_csv(PLASTIC_CSV, sep=";")


def load_plastic() -> pd.DataFrame:
    """Plastic Road Lens data with short column names, integer label and readable class name."""
    df = load_plastic_raw().rename(columns=PLASTIC_COLUMNS)
    df["quality"] = df["quality"].astype(int)
    df["quality_name"] = df["quality"].map(QUALITY_LABELS)
    return df


def split_xy_plastic(df: pd.DataFrame):
    """Features X and 0-based target y (0=Waste, 1=Acceptable, 2=Target, 3=Inefficient)."""
    X = df.drop(columns=["quality", "quality_name"])
    y = df["quality"] - 1
    return X, y


def build_secom_clean(force: bool = False) -> pd.DataFrame:
    """Create SECOM_clean.csv from the official UCI files.

    Joins the 590 sensor columns with the labels/timestamp file (same row order per UCI docs).
    'NaN' strings become real missing values. No imputation here - that happens inside the
    training pipeline to avoid leakage.
    """
    if SECOM_CLEAN_CSV.exists() and not force:
        return pd.read_csv(SECOM_CLEAN_CSV)
    feats = pd.read_csv(SECOM_DATA, sep=r"\s+", header=None, na_values="NaN")
    feats.columns = [f"F{i:03d}" for i in range(feats.shape[1])]
    # each line: <-1|1> "DD/MM/YYYY HH:MM:SS"  (quoted timestamp = one field)
    labels = pd.read_csv(SECOM_LABELS, sep=r"\s+", header=None, names=["PassFail", "Timestamp"])
    labels["Timestamp"] = pd.to_datetime(labels["Timestamp"], format="%d/%m/%Y %H:%M:%S")
    df = pd.concat([feats, labels[["PassFail", "Timestamp"]]], axis=1)
    df.to_csv(SECOM_CLEAN_CSV, index=False)
    return df


def load_secom() -> pd.DataFrame:
    return build_secom_clean()


def split_xy_secom(df: pd.DataFrame):
    """X = sensor columns only; y = 1 for Fail, 0 for Pass (UCI codes -1 pass, 1 fail)."""
    X = df.drop(columns=["PassFail", "Timestamp"])
    y = (df["PassFail"] == 1).astype(int)
    return X, y
