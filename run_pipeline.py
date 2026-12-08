"""Run the complete experiment end to end and write every artefact the app/report use.

    python run_pipeline.py            # full run (~10-20 min on a laptop CPU)
    python run_pipeline.py --skip-secom
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import (CLASS_NAMES, DATA_PROCESSED, DEFAULT_CONTROLLABLE, FIG_DIR, MODELS_DIR,
                        RANDOM_STATE, RESULTS_DIR, TABLE_DIR, TARGET_IDX, WASTE_IDX)
from src.data_loader import build_secom_clean, load_plastic, split_xy_plastic
from src.eda import plastic_eda
from src.evaluation import plot_confusion, plot_roc_curves
from src.experiment import run_comparison, select_best
from src.explainability import (compute_shap, global_importance, permutation_feature_importance,
                                save_overall_bar, save_shap_plots, shap_explainer)
from src.models import make_estimator
from src.preprocessing import iqr_outliers, plastic_preprocessor, stratified_split, validation_report
from src.recommendation import ProcessRecommender

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
np.random.seed(RANDOM_STATE)

MULTI_SCORING = {"f1_macro": "f1_macro", "roc_auc_ovr": "roc_auc_ovr", "accuracy": "accuracy",
                 "precision_macro": "precision_macro", "recall_macro": "recall_macro"}
BIN_SCORING = {"f1": "f1", "roc_auc": "roc_auc", "recall": "recall", "precision": "precision",
               "accuracy": "accuracy"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def jsonable(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, (pd.DataFrame,)): return o.to_dict()
    if isinstance(o, pd.Series): return o.to_dict()
    return str(o)


def main(skip_secom: bool = False):
    t_start = time.time()
    summary: dict = {"python": sys.version.split()[0], "platform": platform.platform()}
    import sklearn, xgboost, shap, streamlit
    summary["versions"] = {"pandas": pd.__version__, "numpy": np.__version__,
                           "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                           "shap": shap.__version__, "streamlit": streamlit.__version__}

    # ---------------------------------------------------------------- Phase 1-2: data + EDA
    log("Phase 1: loading and validating Plastic Road Lens data")
    df = load_plastic()
    val = validation_report(df.drop(columns=["quality_name"]), "quality")
    summary["plastic_validation"] = val
    log(f"  {val}")
    log("Phase 2: EDA")
    eda = plastic_eda(df)
    summary["plastic_top_anova"] = eda["anova"].head(6).to_dict(orient="records")
    summary["plastic_outlier_rows_by_class"] = eda["outlier_rows_by_class"].to_dict()

    X, y = split_xy_plastic(df)
    X_tr, X_te, y_tr, y_te = stratified_split(X, y)
    pd.concat([X_tr, y_tr.rename("label")], axis=1).to_csv(DATA_PROCESSED / "plastic_train.csv", index=False)
    pd.concat([X_te, y_te.rename("label")], axis=1).to_csv(DATA_PROCESSED / "plastic_test.csv", index=False)
    summary["split"] = {"train": len(X_tr), "test": len(X_te),
                        "train_class_counts": y_tr.value_counts().sort_index().tolist(),
                        "test_class_counts": y_te.value_counts().sort_index().tolist()}

    # ---------------------------------------------------------------- Phase 3-5: models
    def build_multi(name):
        return Pipeline([("pre", plastic_preprocessor(name)), ("clf", make_estimator(name, 4))])

    log("Phase 3-5: tuning + comparing six models (4-class, selection = CV macro-F1)")
    res, fitted, probas, preds = run_comparison(X_tr, y_tr, X_te, y_te, build_multi, 4,
                                                MULTI_SCORING, refit="f1_macro", log=log)
    best_name, why = select_best(res, "f1_macro", "roc_auc_ovr")
    log(f"  {why}")
    res.to_csv(RESULTS_DIR / "primary_results.csv", index=False)
    table = res[["Model", "Test Accuracy", "Test Precision (macro)", "Test Recall (macro)",
                 "Test F1 (macro)", "Test ROC-AUC (OvR macro)", "CV f1_macro (mean)",
                 "CV f1_macro (std)", "Training time (s)", "Test Inference ms/sample"]].copy()
    table.columns = ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV macro-F1",
                     "CV macro-F1 std", "Training Time (s)", "Inference (ms/sample)"]
    table.round(4).to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    summary["primary_selection"] = {"best": best_name, "why": why}

    for name in fitted:
        plot_confusion(y_te, preds[name], CLASS_NAMES, f"{name} (test set)",
                       FIG_DIR / f"plastic_cm_{name.lower().replace(' ', '_')}.png")
    best = fitted[best_name]
    cm = plot_confusion(y_te, preds[best_name], CLASS_NAMES, f"Best model: {best_name}",
                        FIG_DIR / "plastic_confusion_best.png")
    plot_roc_curves(y_te, probas, 4, "Plastic Road Lens - micro-avg OvR ROC (test)",
                    FIG_DIR / "plastic_roc_curves.png")
    summary["primary_best_confusion"] = cm.tolist()
    joblib.dump(best, MODELS_DIR / "best_model.pkl")
    joblib.dump(best.named_steps["pre"], MODELS_DIR / "preprocessing_pipeline.pkl")
    joblib.dump(fitted, MODELS_DIR / "plastic_all_models.pkl")

    # Secondary binary experiment: Waste (non-compliant, U0 < 0.4) vs everything compliant.
    log("Secondary experiment: Waste vs Non-waste (binary)")
    yb_tr, yb_te = (y_tr == WASTE_IDX).astype(int), (y_te == WASTE_IDX).astype(int)

    def build_bin(name):
        return Pipeline([("pre", plastic_preprocessor(name)), ("clf", make_estimator(name, 2))])

    res_b, fitted_b, probas_b, preds_b = run_comparison(X_tr, yb_tr, X_te, yb_te, build_bin, 2,
                                                        BIN_SCORING, refit="f1", log=log)
    best_b, why_b = select_best(res_b, "f1", "roc_auc")
    res_b.to_csv(RESULTS_DIR / "binary_waste_results.csv", index=False)
    summary["binary_selection"] = {"best": best_b, "why": why_b}
    plot_confusion(yb_te, preds_b[best_b], ["Non-waste", "Waste"], f"Binary - {best_b}",
                   FIG_DIR / "plastic_binary_confusion_best.png")

    # ---------------------------------------------------------------- Phase 6: SHAP
    log(f"Phase 6: SHAP on {best_name}")
    expl = shap_explainer(best.predict_proba, X_tr, 100)
    sv = compute_shap(expl, X_te)
    np.savez_compressed(RESULTS_DIR / "plastic_shap_test.npz", values=sv.values,
                        base_values=sv.base_values, data=sv.data,
                        feature_names=np.array(sv.feature_names))
    imp = global_importance(sv, CLASS_NAMES)
    imp.to_csv(RESULTS_DIR / "plastic_shap_importance.csv")
    save_overall_bar(imp, f"Global SHAP importance by class ({best_name})",
                     FIG_DIR / "plastic_shap_global_by_class.png")
    waste_rows = np.where(y_te.values == WASTE_IDX)[0]
    for ci in (WASTE_IDX, TARGET_IDX):
        save_shap_plots(sv, CLASS_NAMES, ci, "plastic", FIG_DIR, sample_idx=int(waste_rows[0]))
    pfi = permutation_feature_importance(best, X_te, y_te, "f1_macro")
    pfi.to_csv(RESULTS_DIR / "plastic_permutation_importance.csv", index=False)
    summary["shap_top"] = imp["overall"].head(6).round(4).to_dict()
    summary["shap_top_waste"] = imp["Waste"].sort_values(ascending=False).head(5).round(4).to_dict()
    summary["shap_top_target"] = imp["Target"].sort_values(ascending=False).head(5).round(4).to_dict()
    summary["permutation_top"] = pfi.head(6).round(4).to_dict(orient="records")

    # ---------------------------------------------------------------- Phase 7: recommendation
    log("Phase 7: constrained recommendation on test-set samples (labels NOT used)")
    rec = ProcessRecommender(best, X_tr, DEFAULT_CONTROLLABLE, alpha=1.0, beta=0.2)
    p_te = best.predict_proba(X_te)
    # Demo population chosen from MODEL predictions only: samples the model does not
    # already predict as Target.  Test labels are not used by the optimiser.
    cand_idx = np.where(p_te.argmax(1) != TARGET_IDX)[0]
    rows = []
    for k, i in enumerate(cand_idx):
        r = rec.recommend(X_te.iloc[i], seed=RANDOM_STATE + k)
        rows.append({"test_row": int(i),
                     "pred_class_before": CLASS_NAMES[int(r.current_proba.argmax())],
                     "pred_class_after": CLASS_NAMES[int(r.recommended_proba.argmax())],
                     "P_waste_before": r.current_proba[WASTE_IDX], "P_waste_after": r.recommended_proba[WASTE_IDX],
                     "P_target_before": r.current_proba[TARGET_IDX], "P_target_after": r.recommended_proba[TARGET_IDX],
                     "score_before": r.current_score, "score_after": r.recommended_score,
                     "improved": r.improved, "n_feasible": r.n_feasible, "n_candidates": r.n_candidates,
                     "n_params_changed": int((r.table.loc[r.table.Controllable, "Change"].abs() > 1e-9).sum()),
                     "mean_abs_change_pct": float(r.table.loc[r.table.Controllable, "Change %"].abs().mean())})
    demo = pd.DataFrame(rows)
    demo.to_csv(RESULTS_DIR / "recommendation_demo.csv", index=False)
    # one showcase: highest predicted Waste risk in the test set
    show_i = int(np.argmax(p_te[:, WASTE_IDX]))
    show = rec.recommend(X_te.iloc[show_i])
    show.table.round(4).to_csv(RESULTS_DIR / "recommendation_showcase.csv")
    summary["recommendation"] = {
        "controllable": DEFAULT_CONTROLLABLE, "alpha": 1.0, "beta": 0.2,
        "nn_threshold": rec.nn_threshold, "n_samples": len(demo),
        "pct_improved": float(demo["improved"].mean() * 100),
        "mean_P_waste_before": float(demo.P_waste_before.mean()), "mean_P_waste_after": float(demo.P_waste_after.mean()),
        "mean_P_target_before": float(demo.P_target_before.mean()), "mean_P_target_after": float(demo.P_target_after.mean()),
        "pct_pred_target_after": float((demo.pred_class_after == "Target").mean() * 100),
        "median_mean_abs_change_pct": float(demo.mean_abs_change_pct.median()),
        "showcase": {"test_row": show_i,
                     "P_waste": [float(show.current_proba[WASTE_IDX]), float(show.recommended_proba[WASTE_IDX])],
                     "P_target": [float(show.current_proba[TARGET_IDX]), float(show.recommended_proba[TARGET_IDX])],
                     "class": [CLASS_NAMES[int(show.current_proba.argmax())], CLASS_NAMES[int(show.recommended_proba.argmax())]]},
    }
    joblib.dump({"controllable": DEFAULT_CONTROLLABLE, "alpha": 1.0, "beta": 0.2}, MODELS_DIR / "recommender_config.pkl")
    log(f"  {summary['recommendation']}")

    # ---------------------------------------------------------------- Phase 9: SECOM
    if not skip_secom:
        log("Phase 9: SECOM external validation")
        build_secom_clean()
        from src.external_validation import run_secom
        sec = run_secom(log=log)
        joblib.dump(sec["best"], MODELS_DIR / "secom_best_model.pkl")
        r = sec["results"]
        ext = pd.DataFrame({
            "Model": res["Model"],
            "Plastic Lens F1 (macro)": res["Test F1 (macro)"].values,
            "Plastic Lens ROC-AUC (OvR)": res["Test ROC-AUC (OvR macro)"].values,
            "Plastic Lens CV macro-F1": res["CV f1_macro (mean)"].values,
        }).merge(r[["Model", "Test F1 (Fail)", "Test F1 (Fail) @tuned", "Test F1 (macro)", "Test ROC-AUC",
                    "CV roc_auc (mean)", "CV roc_auc (std)", "CV average_precision (mean)"]]
                 .rename(columns={"Test F1 (Fail)": "SECOM F1 Fail @0.5", "Test F1 (Fail) @tuned": "SECOM F1 Fail @OOF-threshold",
                                  "Test F1 (macro)": "SECOM F1 (macro) @0.5", "Test ROC-AUC": "SECOM ROC-AUC",
                                  "CV roc_auc (mean)": "SECOM CV ROC-AUC", "CV roc_auc (std)": "SECOM CV ROC-AUC std",
                                  "CV average_precision (mean)": "SECOM CV PR-AUC"}), on="Model")
        ext.round(4).to_csv(RESULTS_DIR / "external_validation_results.csv", index=False)
        ext["Plastic rank"] = ext["Plastic Lens CV macro-F1"].rank(ascending=False).astype(int)
        ext["SECOM rank"] = ext["SECOM CV ROC-AUC"].rank(ascending=False).astype(int)
        summary["secom"] = {k: v for k, v in sec.items() if k not in ("best", "results", "shap_importance")}
        summary["secom"]["shap_top"] = sec["shap_importance"]["overall"].head(8).round(4).to_dict()
        summary["rank_comparison"] = ext[["Model", "Plastic rank", "SECOM rank"]].to_dict(orient="records")

    summary["runtime_min"] = (time.time() - t_start) / 60
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=jsonable))
    log(f"Done in {summary['runtime_min']:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-secom", action="store_true")
    main(**{"skip_secom": ap.parse_args().skip_secom})
