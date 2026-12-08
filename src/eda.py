"""Exploratory data analysis: figures saved to reports/figures, tables to reports/tables."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import f_classif

from .config import CLASS_NAMES, FEATURE_UNITS, FIG_DIR, TABLE_DIR
from .preprocessing import iqr_outliers

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"Waste": "#d1495b", "Acceptable": "#edae49", "Target": "#00798c", "Inefficient": "#6c757d"}


def _save(fig, name):
    path = FIG_DIR / name
    fig.tight_layout(); fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return path


def plastic_eda(df: pd.DataFrame) -> dict:
    """Full EDA on the Plastic Road Lens data. Returns small summary tables."""
    feats = [c for c in df.columns if c not in ("quality", "quality_name")]
    order = CLASS_NAMES

    # 1. Target distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["quality_name"].value_counts().reindex(order)
    ax.bar(order, counts.values, color=[PALETTE[c] for c in order])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, str(v), ha="center")
    ax.set_title("Quality class distribution (Plastic Road Lens)"); ax.set_ylabel("Samples")
    _save(fig, "plastic_01_class_distribution.png")

    # 2-3. Histograms
    fig, axes = plt.subplots(4, 4, figsize=(16, 13))
    for ax, f in zip(axes.ravel(), feats):
        sns.histplot(df[f], kde=True, ax=ax, color="#30638e")
        ax.set_title(f"{f} [{FEATURE_UNITS[f]}]", fontsize=10); ax.set_xlabel("")
    for ax in axes.ravel()[len(feats):]:
        ax.axis("off")
    fig.suptitle("Feature distributions", fontsize=15)
    _save(fig, "plastic_02_histograms.png")

    # 4 + 10. Box plots per class
    fig, axes = plt.subplots(4, 4, figsize=(17, 14))
    for ax, f in zip(axes.ravel(), feats):
        sns.boxplot(data=df, x="quality_name", y=f, order=order, hue="quality_name",
                    palette=PALETTE, ax=ax, legend=False)
        ax.set_title(f, fontsize=10); ax.set_xlabel(""); ax.tick_params(axis="x", labelsize=8)
    for ax in axes.ravel()[len(feats):]:
        ax.axis("off")
    fig.suptitle("Process parameters by quality class", fontsize=15)
    _save(fig, "plastic_03_boxplots_by_class.png")

    # 5. Correlation matrix
    corr = df[feats].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True,
                annot_kws={"size": 7}, ax=ax)
    ax.set_title("Pearson correlation of process parameters")
    _save(fig, "plastic_04_correlation.png")
    corr.to_csv(TABLE_DIR / "plastic_correlation.csv")

    # 6. Feature-vs-target: one-way ANOVA F (descriptive EDA on full data, not used for modelling)
    F, p = f_classif(df[feats], df["quality"])
    anova = pd.DataFrame({"feature": feats, "F": F, "p_value": p}).sort_values("F", ascending=False)
    anova.to_csv(TABLE_DIR / "plastic_anova_feature_vs_class.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=anova, y="feature", x="F", color="#00798c", ax=ax)
    ax.set_title("Feature vs quality class: ANOVA F-statistic (higher = means differ more)")
    _save(fig, "plastic_05_anova_feature_vs_class.png")

    # 7. Outliers (IQR rule) - reported, not removed
    out = iqr_outliers(df[feats]).round(3)
    out.to_csv(TABLE_DIR / "plastic_outliers_iqr.csv")
    out_by_class = {}
    q1, q3 = df[feats].quantile(0.25), df[feats].quantile(0.75)
    mask = (df[feats] < q1 - 1.5 * (q3 - q1)) | (df[feats] > q3 + 1.5 * (q3 - q1))
    out_by_class = df.loc[mask.any(axis=1), "quality_name"].value_counts().reindex(order).fillna(0)
    out_by_class.to_csv(TABLE_DIR / "plastic_outlier_rows_by_class.csv")

    # 8. Pairwise relationships of the 4 most class-discriminative features
    top4 = anova["feature"].head(4).tolist()
    g = sns.pairplot(df[top4 + ["quality_name"]], hue="quality_name", hue_order=order,
                     palette=PALETTE, plot_kws={"s": 12, "alpha": 0.6}, corner=True)
    g.figure.suptitle("Pairwise relationships (top-4 ANOVA features)", y=1.02)
    g.savefig(FIG_DIR / "plastic_06_pairplot_top4.png", dpi=130); plt.close(g.figure)

    # 9. Parameter ranges
    ranges = df[feats].describe().T[["min", "25%", "50%", "75%", "max", "mean", "std"]]
    ranges.insert(0, "unit", [FEATURE_UNITS[f] for f in feats])
    ranges.round(3).to_csv(TABLE_DIR / "plastic_parameter_ranges.csv")

    # 10b. Class-wise means
    means = df.groupby("quality_name")[feats].mean().reindex(order).T
    means.round(3).to_csv(TABLE_DIR / "plastic_classwise_means.csv")

    # Violin of the top-4
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, f in zip(axes, top4):
        sns.violinplot(data=df, x="quality_name", y=f, order=order, hue="quality_name",
                       palette=PALETTE, ax=ax, legend=False, cut=0)
        ax.set_xlabel(""); ax.set_title(f)
    _save(fig, "plastic_07_violin_top4.png")

    return {"anova": anova, "outliers": out, "outlier_rows_by_class": out_by_class,
            "ranges": ranges, "classwise_means": means, "top4": top4}


def secom_eda(df: pd.DataFrame) -> dict:
    X = df.drop(columns=["PassFail", "Timestamp"])
    miss = X.isna().mean() * 100
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    vc = df["PassFail"].map({-1: "Pass", 1: "Fail"}).value_counts()
    axes[0].bar(vc.index, vc.values, color=["#00798c", "#d1495b"])
    for i, v in enumerate(vc.values):
        axes[0].text(i, v + 10, str(v), ha="center")
    axes[0].set_title("SECOM class distribution")
    axes[1].hist(miss, bins=40, color="#30638e")
    axes[1].set_title("Missing % per sensor feature"); axes[1].set_xlabel("% missing")
    axes[1].set_ylabel("Number of features")
    _save(fig, "secom_01_class_and_missing.png")
    std = X.std()
    return {"n_rows": len(df), "n_features": X.shape[1],
            "missing_cells_pct": float(X.isna().mean().mean() * 100),
            "features_gt50_missing": int((miss > 50).sum()),
            "features_any_missing": int((miss > 0).sum()),
            "constant_features": int((std.fillna(0) == 0).sum()),
            "class_counts": vc.to_dict(),
            "time_span": (df["Timestamp"].min(), df["Timestamp"].max())}
