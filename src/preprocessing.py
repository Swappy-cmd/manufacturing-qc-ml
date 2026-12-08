"""Data validation and leakage-safe preprocessing pipelines."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import RANDOM_STATE, TEST_SIZE

SCALE_SENSITIVE = {"Logistic Regression", "SVM", "MLP"}


# ---------------------------------------------------------------- validation
def validation_report(df: pd.DataFrame, target: str) -> dict:
    """Missing values, duplicates, dtypes and label check. Nothing is modified."""
    feats = df.drop(columns=[c for c in df.columns if c in (target, "quality_name", "Timestamp")])
    return {
        "n_rows": len(df),
        "n_features": feats.shape[1],
        "missing_cells": int(feats.isna().sum().sum()),
        "missing_pct": float(feats.isna().mean().mean() * 100),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows": int(feats.duplicated().sum()),
        "non_numeric_features": [c for c in feats.columns if not pd.api.types.is_numeric_dtype(feats[c])],
        "labels": df[target].value_counts().sort_index().to_dict(),
    }


def iqr_outliers(X: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Per-feature count of values outside [Q1-k*IQR, Q3+k*IQR]. Reported, not removed."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    mask = (X < lo) | (X > hi)
    return pd.DataFrame({"lower_fence": lo, "upper_fence": hi,
                         "n_outliers": mask.sum(), "pct_outliers": mask.mean() * 100})


def stratified_split(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


# ---------------------------------------------------------------- plastic pipeline
def plastic_preprocessor(model_name: str):
    """All 13 features are numeric with no missing values -> only scaling, and only where needed."""
    return StandardScaler() if model_name in SCALE_SENSITIVE else "passthrough"


# ---------------------------------------------------------------- SECOM pipeline
class HighMissingDropper(BaseEstimator, TransformerMixin):
    """Drop columns whose missing fraction (computed on the TRAINING fold only) exceeds a threshold."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.keep_ = np.isnan(X).mean(axis=0) <= self.threshold
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]


def secom_preprocessor(k_features: int = 40) -> Pipeline:
    """Fitted inside every CV fold: drop >50 % missing -> median impute -> drop constant
    -> standardise -> univariate ANOVA-F selection of k features."""
    return Pipeline([
        ("drop_missing", HighMissingDropper(0.5)),
        ("impute", SimpleImputer(strategy="median")),
        ("variance", VarianceThreshold(threshold=1e-8)),
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=k_features)),
    ])


def secom_selected_feature_names(pre: Pipeline, columns) -> list[str]:
    """Map the fitted SECOM preprocessor back to the original column names it kept."""
    cols = np.asarray(columns)[pre.named_steps["drop_missing"].keep_]
    cols = cols[pre.named_steps["variance"].get_support()]
    return list(cols[pre.named_steps["select"].get_support()])
