"""Metrics and evaluation plots."""
from __future__ import annotations

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.preprocessing import label_binarize


def evaluate(model, X_test, y_test, n_classes: int) -> dict:
    """Test-set metrics. Called once per model AFTER selection has been made on CV scores."""
    t0 = time.perf_counter()
    proba = model.predict_proba(X_test)
    pred = np.argmax(proba, axis=1) if n_classes > 2 else (proba[:, 1] >= 0.5).astype(int)
    infer_ms = (time.perf_counter() - t0) / len(X_test) * 1000
    out = {"Accuracy": accuracy_score(y_test, pred),
           "Inference ms/sample": infer_ms}
    if n_classes > 2:
        out.update({
            "Precision (macro)": precision_score(y_test, pred, average="macro", zero_division=0),
            "Recall (macro)": recall_score(y_test, pred, average="macro", zero_division=0),
            "F1 (macro)": f1_score(y_test, pred, average="macro", zero_division=0),
            "F1 (weighted)": f1_score(y_test, pred, average="weighted", zero_division=0),
            "ROC-AUC (OvR macro)": roc_auc_score(y_test, proba, multi_class="ovr", average="macro"),
        })
    else:
        out.update({
            "Precision (Fail)": precision_score(y_test, pred, zero_division=0),
            "Recall (Fail)": recall_score(y_test, pred, zero_division=0),
            "F1 (Fail)": f1_score(y_test, pred, zero_division=0),
            "F1 (macro)": f1_score(y_test, pred, average="macro", zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, proba[:, 1]),
        })
    return out, proba, pred


def fit_time(best_pipeline, X_train, y_train) -> float:
    """Seconds to train the final (tuned) configuration once on the full training set."""
    m = clone(best_pipeline)
    t0 = time.perf_counter()
    m.fit(X_train, y_train)
    return time.perf_counter() - t0


def plot_confusion(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels,
                cbar=False, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return cm


def plot_roc_curves(y_test, probas: dict, n_classes: int, title: str, path):
    """Binary: one ROC per model. Multi-class: micro-averaged OvR ROC per model."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, proba in probas.items():
        if n_classes > 2:
            yb = label_binarize(y_test, classes=list(range(n_classes)))
            fpr, tpr, _ = roc_curve(yb.ravel(), proba.ravel())
            auc = roc_auc_score(yb, proba, average="micro")
        else:
            fpr, tpr, _ = roc_curve(y_test, proba[:, 1])
            auc = roc_auc_score(y_test, proba[:, 1])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(title); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
