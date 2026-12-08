"""Model zoo, search spaces and the common tuning routine (identical CV for every model)."""
from __future__ import annotations

import time

from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import CV_FOLDS, N_ITER_SEARCH, N_JOBS, RANDOM_STATE

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM", "XGBoost", "MLP"]


def make_estimator(name: str, n_classes: int, balanced: bool = False, pos_weight: float = 1.0):
    """Base estimator. `balanced` turns on class weighting (used for imbalanced SECOM)."""
    cw = "balanced" if balanced else None
    rs = RANDOM_STATE
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=5000, class_weight=cw, random_state=rs)
    if name == "Decision Tree":
        return DecisionTreeClassifier(class_weight=cw, random_state=rs)
    if name == "Random Forest":
        return RandomForestClassifier(class_weight=cw, random_state=rs, n_jobs=1)
    if name == "SVM":
        return SVC(probability=True, class_weight=cw, random_state=rs)
    if name == "XGBoost":
        obj = "multi:softprob" if n_classes > 2 else "binary:logistic"
        return XGBClassifier(objective=obj, tree_method="hist", n_jobs=1, random_state=rs,
                             eval_metric="mlogloss" if n_classes > 2 else "logloss",
                             scale_pos_weight=pos_weight if n_classes == 2 else None)
    if name == "MLP":
        # MLP has no class_weight; imbalance on SECOM is handled by the AUC-based selection.
        return MLPClassifier(early_stopping=True, random_state=rs)
    raise ValueError(name)


def search_space(name: str) -> dict:
    """Compact search spaces (prefixed for the Pipeline step 'clf')."""
    spaces = {
        "Logistic Regression": {"clf__C": loguniform(1e-3, 1e2),
                                # l1_ratio 0 = L2 penalty, 1 = L1 (sklearn>=1.8 replaces `penalty`)
                                "clf__l1_ratio": [0.0, 0.5, 1.0], "clf__solver": ["saga"]},
        "Decision Tree": {"clf__max_depth": [3, 5, 8, 12, None],
                          "clf__min_samples_split": randint(2, 20),
                          "clf__min_samples_leaf": randint(1, 10),
                          "clf__criterion": ["gini", "entropy"]},
        "Random Forest": {"clf__n_estimators": [100, 200, 300],
                          "clf__max_depth": [5, 10, 15, None],
                          "clf__min_samples_split": randint(2, 10),
                          "clf__max_features": ["sqrt", "log2", 0.5]},
        "SVM": {"clf__C": loguniform(1e-2, 1e3), "clf__kernel": ["rbf", "linear"],
                "clf__gamma": ["scale", "auto"]},
        "XGBoost": {"clf__n_estimators": [100, 200, 400], "clf__max_depth": [2, 3, 4, 6],
                    "clf__learning_rate": loguniform(0.01, 0.3),
                    "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.6, 0.4)},
        "MLP": {"clf__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
                "clf__alpha": loguniform(1e-5, 1e-1),
                "clf__learning_rate_init": loguniform(1e-4, 1e-2), "clf__max_iter": [500, 1000]},
    }
    return spaces[name]


def cv_splitter():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def tune(name: str, pipeline: Pipeline, X_train, y_train, scoring, refit: str):
    """RandomizedSearchCV on the TRAINING set only. Returns (search, wall-clock seconds)."""
    search = RandomizedSearchCV(pipeline, search_space(name), n_iter=N_ITER_SEARCH,
                                scoring=scoring, refit=refit, cv=cv_splitter(),
                                random_state=RANDOM_STATE, n_jobs=N_JOBS, error_score="raise")
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    return search, time.perf_counter() - t0
