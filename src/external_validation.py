"""SECOM external validation: same six model families, separate dedicated pipeline.

SECOM is a different manufacturing domain (semiconductor fab, anonymised sensors). It is
never merged with the Plastic Road Lens data. The question asked here is only whether the
comparative ML + XAI *methodology* stays useful on a harder, high-dimensional, imbalanced
problem - not whether the lens process parameters transfer.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .config import FIG_DIR, RESULTS_DIR
from .data_loader import load_secom, split_xy_secom
from .eda import secom_eda
from .evaluation import plot_confusion, plot_roc_curves
from .experiment import run_comparison, select_best, tune_threshold_oof
from .explainability import compute_shap, global_importance, save_shap_plots, shap_explainer
from .models import MODEL_NAMES, make_estimator
from .preprocessing import secom_preprocessor, secom_selected_feature_names, stratified_split
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

SECOM_SCORING = {"roc_auc": "roc_auc", "average_precision": "average_precision",
                 "f1": "f1", "f1_macro": "f1_macro"}


def run_secom(log=print) -> dict:
    df = load_secom()
    eda = secom_eda(df)
    X, y = split_xy_secom(df)
    X_tr, X_te, y_tr, y_te = stratified_split(X, y)
    pos_weight = float((y_tr == 0).sum() / (y_tr == 1).sum())

    def build(name):
        return Pipeline([("pre", secom_preprocessor(40)),
                         ("clf", make_estimator(name, 2, balanced=True, pos_weight=pos_weight))])

    log("SECOM: comparing six models (selection metric = CV ROC-AUC)")
    res, fitted, probas, preds = run_comparison(X_tr, y_tr, X_te, y_te, build, 2,
                                                SECOM_SCORING, refit="roc_auc", log=log)

    # Leakage-safe decision threshold per model from out-of-fold training predictions.
    thr_rows = []
    for name in MODEL_NAMES:
        t, oof_f1 = tune_threshold_oof(fitted[name], X_tr, y_tr)
        pt = (probas[name][:, 1] >= t).astype(int)
        thr_rows.append({"Model": name, "OOF-tuned threshold": t, "OOF F1 (Fail)": oof_f1,
                         "Test F1 (Fail) @tuned": f1_score(y_te, pt, zero_division=0),
                         "Test Precision (Fail) @tuned": precision_score(y_te, pt, zero_division=0),
                         "Test Recall (Fail) @tuned": recall_score(y_te, pt, zero_division=0)})
    res = res.merge(pd.DataFrame(thr_rows), on="Model")
    best_name, why = select_best(res, "roc_auc", "average_precision")
    log(f"  SECOM best: {why}")

    best = fitted[best_name]
    t_best = float(res.loc[res.Model == best_name, "OOF-tuned threshold"].iloc[0])
    plot_confusion(y_te, (probas[best_name][:, 1] >= t_best).astype(int), ["Pass", "Fail"],
                   f"SECOM - {best_name} (threshold {t_best:.2f})", FIG_DIR / "secom_confusion_best.png")
    cm_default = confusion_matrix(y_te, preds[best_name])
    plot_roc_curves(y_te, probas, 2, "SECOM ROC curves (test set)", FIG_DIR / "secom_roc_curves.png")

    # SHAP on the fitted classifier, in the space of the 40 selected sensor features.
    pre, clf = best.named_steps["pre"], best.named_steps["clf"]
    names = secom_selected_feature_names(pre, X_tr.columns)
    Ztr = pd.DataFrame(pre.transform(X_tr), columns=names)
    Zte = pd.DataFrame(pre.transform(X_te), columns=names)
    log("  SECOM SHAP ...")
    expl = shap_explainer(clf.predict_proba, Ztr, 100)
    sv = compute_shap(expl, Zte)
    imp = global_importance(sv, ["Pass", "Fail"])
    imp.to_csv(RESULTS_DIR / "secom_shap_importance.csv")
    fail_rows = np.where(y_te.values == 1)[0]
    save_shap_plots(sv, ["Pass", "Fail"], 1, "secom", FIG_DIR,
                    sample_idx=int(fail_rows[0]) if len(fail_rows) else 0)

    res.to_csv(RESULTS_DIR / "secom_model_comparison.csv", index=False)
    return {"eda": eda, "results": res, "best_name": best_name, "why": why, "best": best,
            "threshold": t_best, "cm_default": cm_default.tolist(),
            "selected_features": names, "shap_importance": imp,
            "n_train": len(X_tr), "n_test": len(X_te), "pos_weight": pos_weight,
            "test_fail": int(y_te.sum())}
