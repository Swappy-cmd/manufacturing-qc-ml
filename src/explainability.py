"""SHAP + permutation-importance explanations.

SHAP values describe how the MODEL's output depends on each input (association), not
physical cause and effect.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from .config import RANDOM_STATE


def shap_explainer(predict_proba, background: pd.DataFrame, n_background: int = 100):
    """Model-agnostic SHAP (permutation algorithm) on predict_proba, so values are in
    probability units and work identically for any of the six model families."""
    bg = shap.sample(background, min(n_background, len(background)), random_state=RANDOM_STATE)
    masker = shap.maskers.Independent(bg)
    return shap.Explainer(predict_proba, masker, algorithm="permutation", seed=RANDOM_STATE)


def compute_shap(explainer, X: pd.DataFrame):
    return explainer(X, max_evals=2 * X.shape[1] + 1 + 200, silent=True)


def global_importance(sv, class_names) -> pd.DataFrame:
    """Mean |SHAP| per feature and class (multi-output explanation: n x features x classes)."""
    vals = np.abs(sv.values)
    if vals.ndim == 2:
        vals = vals[:, :, None]
    imp = pd.DataFrame(vals.mean(axis=0), index=sv.feature_names, columns=class_names)
    imp["overall"] = imp.mean(axis=1)
    return imp.sort_values("overall", ascending=False)


def save_shap_plots(sv, class_names, class_idx: int, prefix: str, fig_dir, sample_idx: int = 0):
    """Bar plot of overall importance, beeswarm + waterfall for one class of interest."""
    single = sv[:, :, class_idx] if sv.values.ndim == 3 else sv
    cname = class_names[class_idx]
    paths = {}

    plt.figure()
    shap.plots.beeswarm(single, max_display=15, show=False)
    plt.title(f"SHAP summary - effect on P({cname})")
    paths["beeswarm"] = fig_dir / f"{prefix}_shap_summary_{cname.lower()}.png"
    plt.gcf().set_size_inches(8, 6); plt.tight_layout(); plt.savefig(paths["beeswarm"], dpi=150); plt.close()

    plt.figure()
    shap.plots.bar(single, max_display=15, show=False)
    plt.title(f"Mean |SHAP| for P({cname})")
    paths["bar"] = fig_dir / f"{prefix}_shap_bar_{cname.lower()}.png"
    plt.gcf().set_size_inches(8, 6); plt.tight_layout(); plt.savefig(paths["bar"], dpi=150); plt.close()

    plt.figure()
    shap.plots.waterfall(single[sample_idx], max_display=12, show=False)
    plt.title(f"Local explanation (test sample {sample_idx}) - P({cname})")
    paths["waterfall"] = fig_dir / f"{prefix}_shap_waterfall_{cname.lower()}_sample{sample_idx}.png"
    plt.gcf().set_size_inches(8, 6); plt.tight_layout(); plt.savefig(paths["waterfall"], dpi=150); plt.close()
    return paths


def save_overall_bar(imp: pd.DataFrame, title: str, path, top: int = 15):
    d = imp.drop(columns="overall").head(top)
    ax = d.iloc[::-1].plot.barh(stacked=True, figsize=(9, 6), colormap="tab10")
    ax.set_xlabel("mean |SHAP value| (probability units)"); ax.set_title(title)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def permutation_feature_importance(model, X, y, scoring: str) -> pd.DataFrame:
    r = permutation_importance(model, X, y, scoring=scoring, n_repeats=10,
                               random_state=RANDOM_STATE, n_jobs=2)
    return (pd.DataFrame({"feature": X.columns, "importance_mean": r.importances_mean,
                          "importance_std": r.importances_std})
            .sort_values("importance_mean", ascending=False))


def plain_language(sv_row, class_name: str, top: int = 4) -> list[str]:
    """Sentences like 'melt_temp = 106.2 increased the model's predicted P(Waste) by 0.12'."""
    order = np.argsort(-np.abs(sv_row.values))[:top]
    out = []
    for i in order:
        v = sv_row.values[i]
        verb = "increased" if v > 0 else "decreased"
        out.append(f"{sv_row.feature_names[i]} = {sv_row.data[i]:.3g} {verb} the model's "
                   f"predicted probability of {class_name} by {abs(v):.3f}.")
    return out
