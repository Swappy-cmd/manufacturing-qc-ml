"""Build the five walkthrough notebooks in notebooks/ (they reuse src/ and the saved results)."""
from pathlib import Path

import nbformat as nbf

NB = Path(__file__).parent / "notebooks"
SETUP = """import sys, json, pathlib
ROOT = pathlib.Path.cwd().parent if pathlib.Path.cwd().name == 'notebooks' else pathlib.Path.cwd()
sys.path.insert(0, str(ROOT))
import pandas as pd, numpy as np
from IPython.display import Image, display
from src.config import FIG_DIR, TABLE_DIR, RESULTS_DIR
pd.set_option('display.width', 200)
show = lambda name: display(Image(filename=str(FIG_DIR / name)))
summary = json.loads((RESULTS_DIR / 'summary.json').read_text())"""

BOOKS = {
    "01_data_exploration.ipynb": [
        ("md", "# 01 - Data exploration (Plastic Road Lens)\nRaw schema, labels, descriptive statistics and EDA figures."),
        ("code", SETUP),
        ("code", "from src.data_loader import load_plastic_raw, load_plastic\nraw = load_plastic_raw(); print(raw.shape); raw.head()"),
        ("code", "df = load_plastic(); df.describe().T"),
        ("code", "df['quality_name'].value_counts()"),
        ("code", "for f in ['plastic_01_class_distribution.png','plastic_02_histograms.png','plastic_03_boxplots_by_class.png',\n          'plastic_04_correlation.png','plastic_05_anova_feature_vs_class.png','plastic_06_pairplot_top4.png','plastic_07_violin_top4.png']:\n    show(f)"),
        ("code", "pd.read_csv(TABLE_DIR / 'plastic_anova_feature_vs_class.csv')"),
        ("code", "pd.read_csv(TABLE_DIR / 'plastic_classwise_means.csv', index_col=0)"),
    ],
    "02_preprocessing.ipynb": [
        ("md", "# 02 - Validation and preprocessing\nMissing values, duplicates, dtypes, outliers, split and the leakage-safe pipeline."),
        ("code", SETUP),
        ("code", "from src.data_loader import load_plastic, split_xy_plastic\nfrom src.preprocessing import validation_report, iqr_outliers, stratified_split\ndf = load_plastic()\nvalidation_report(df.drop(columns=['quality_name']), 'quality')"),
        ("code", "X, y = split_xy_plastic(df)\niqr_outliers(X).round(3)"),
        ("code", "pd.read_csv(TABLE_DIR / 'plastic_outlier_rows_by_class.csv', index_col=0)"),
        ("md", "Outliers are kept: they are concentrated in specific quality classes, i.e. they carry class information rather than being sensor glitches."),
        ("code", "X_tr, X_te, y_tr, y_te = stratified_split(X, y)\nprint(len(X_tr), len(X_te)); print(y_tr.value_counts().sort_index().tolist(), y_te.value_counts().sort_index().tolist())"),
        ("md", "Scaling (StandardScaler) is placed **inside** each model's Pipeline for Logistic Regression, SVM and MLP, so it is re-fitted on each CV training fold only. Tree models use raw features."),
    ],
    "03_model_comparison.ipynb": [
        ("md", "# 03 - Model comparison\nSix models, RandomizedSearchCV (15 configs) with stratified 5-fold CV on the training set; test set used once."),
        ("code", SETUP),
        ("code", "pd.read_csv(RESULTS_DIR / 'model_comparison.csv')"),
        ("code", "print(summary['primary_selection']['why'])"),
        ("code", "show('plastic_confusion_best.png'); show('plastic_roc_curves.png')"),
        ("code", "pd.read_csv(RESULTS_DIR / 'primary_results.csv')[['Model','Best params']]"),
        ("md", "## Secondary binary experiment: Waste vs Non-waste"),
        ("code", "print(summary['binary_selection']['why'])\npd.read_csv(RESULTS_DIR / 'binary_waste_results.csv').filter(regex='Model|CV f1 \\\\(mean\\\\)|Test')"),
    ],
    "04_shap_analysis.ipynb": [
        ("md", "# 04 - SHAP explainability and process recommendation"),
        ("code", SETUP),
        ("code", "pd.read_csv(RESULTS_DIR / 'plastic_shap_importance.csv', index_col=0).round(4)"),
        ("code", "for f in ['plastic_shap_global_by_class.png','plastic_shap_summary_waste.png','plastic_shap_summary_target.png']:\n    show(f)"),
        ("code", "pd.read_csv(RESULTS_DIR / 'plastic_permutation_importance.csv')"),
        ("md", "## Constrained recommendation demo"),
        ("code", "import joblib\nfrom src.config import MODELS_DIR, DATA_PROCESSED, DEFAULT_CONTROLLABLE, CLASS_NAMES\nfrom src.recommendation import ProcessRecommender\nbest = joblib.load(MODELS_DIR / 'best_model.pkl')\ntr = pd.read_csv(DATA_PROCESSED / 'plastic_train.csv'); te = pd.read_csv(DATA_PROCESSED / 'plastic_test.csv')\nrec = ProcessRecommender(best, tr.drop(columns='label'), DEFAULT_CONTROLLABLE)\ni = int(best.predict_proba(te.drop(columns='label'))[:, 0].argmax())\nr = rec.recommend(te.drop(columns='label').iloc[i])\nprint('P before', dict(zip(CLASS_NAMES, r.current_proba.round(3))))\nprint('P after ', dict(zip(CLASS_NAMES, r.recommended_proba.round(3))))\nr.table.round(3)"),
        ("code", "summary['recommendation']"),
    ],
    "05_external_validation.ipynb": [
        ("md", "# 05 - External validation on SECOM\nSeparate dataset, separate pipeline, never merged with the lens data."),
        ("code", SETUP),
        ("code", "summary['secom']['eda']"),
        ("code", "show('secom_01_class_and_missing.png')"),
        ("code", "pd.read_csv(RESULTS_DIR / 'secom_model_comparison.csv').drop(columns=['Best params'])"),
        ("code", "print(summary['secom']['why'])\nshow('secom_roc_curves.png'); show('secom_confusion_best.png')"),
        ("code", "pd.read_csv(RESULTS_DIR / 'external_validation_results.csv')"),
        ("code", "show('secom_shap_bar_fail.png')"),
    ],
}

for name, cells in BOOKS.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(s) if t == "md" else nbf.v4.new_code_cell(s) for t, s in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, NB / name)
    print("wrote", name)
