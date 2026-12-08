"""Common comparative experiment used for BOTH datasets (same models, same CV protocol).

Protocol
  * stratified 80/20 split done by the caller;
  * every model tuned with RandomizedSearchCV + stratified 5-fold CV on the training set only;
  * the best model is chosen from CV scores (never from the test set);
  * the test set is used once, at the end, to report every model's held-out performance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_predict

from .evaluation import evaluate, fit_time
from .models import MODEL_NAMES, cv_splitter, tune


def run_comparison(X_train, y_train, X_test, y_test, build_pipeline, n_classes: int,
                   scoring: dict, refit: str, log=print):
    rows, fitted, probas, preds = [], {}, {}, {}
    for name in MODEL_NAMES:
        log(f"  tuning {name} ...")
        search, search_s = tune(name, build_pipeline(name), X_train, y_train, scoring, refit)
        best = search.best_estimator_
        i = search.best_index_
        cv = {f"CV {k} (mean)": search.cv_results_[f"mean_test_{k}"][i] for k in scoring}
        cv.update({f"CV {k} (std)": search.cv_results_[f"std_test_{k}"][i] for k in scoring})
        test, proba, pred = evaluate(best, X_test, y_test, n_classes)
        row = {"Model": name, **cv, **{f"Test {k}": v for k, v in test.items()},
               "Training time (s)": fit_time(best, X_train, y_train),
               "Search time (s)": search_s,
               "Best params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()}}
        rows.append(row)
        fitted[name], probas[name], preds[name] = best, proba, pred
        log(f"    CV {refit}={cv[f'CV {refit} (mean)']:.4f}")
    return pd.DataFrame(rows), fitted, probas, preds


def select_best(results: pd.DataFrame, primary: str, secondary: str, tol: float = 0.005) -> tuple[str, str]:
    """Pick by CV `primary` metric; models within `tol` of the top are tie-broken by CV
    `secondary`, then by shorter training time. Returns (model name, written justification)."""
    p, s = f"CV {primary} (mean)", f"CV {secondary} (mean)"
    top = results[p].max()
    tied = results[results[p] >= top - tol].sort_values([s, "Training time (s)"], ascending=[False, True])
    best = tied.iloc[0]
    why = (f"{best['Model']} selected: highest cross-validated {primary} on the training set "
           f"({best[p]:.4f} ± {best[p.replace('mean', 'std')]:.4f}).")
    if len(tied) > 1:
        others = ", ".join(f"{m} ({v:.4f})" for m, v in zip(tied["Model"].iloc[1:], tied[p].iloc[1:]))
        why = (f"{best['Model']} selected. Models within {tol} CV {primary} of the best "
               f"[{best['Model']} ({best[p]:.4f}), {others}] were treated as tied and the tie was "
               f"broken by CV {secondary} ({best[s]:.4f}).")
    return best["Model"], why


def tune_threshold_oof(pipeline, X_train, y_train) -> tuple[float, float]:
    """Binary only: choose the decision threshold that maximises F1 on OUT-OF-FOLD training
    predictions (no test data involved). Returns (threshold, oof F1)."""
    oof = cross_val_predict(clone(pipeline), X_train, y_train, cv=cv_splitter(),
                            method="predict_proba", n_jobs=2)[:, 1]
    grid = np.linspace(0.02, 0.9, 89)
    f1s = [f1_score(y_train, (oof >= t).astype(int), zero_division=0) for t in grid]
    j = int(np.argmax(f1s))
    return float(grid[j]), float(f1s[j])
