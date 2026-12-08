# Intelligent Manufacturing Quality Control

**Team:** Swapnil Gupta (1RV24CS294) and Suhaas Raju Kiran (1RV24CS286), AI & ML experiential learning, RVCE (5th sem, 2026).
**Comparative ML-Based Defect Prediction, Explainability and Process Recommendation**

| Best model (confusion matrix) | What drives each prediction (SHAP) |
|---|---|
| ![](docs/plastic_confusion_best.png) | ![](docs/plastic_shap_global_by_class.png) |


PREDICT → EXPLAIN → RECOMMEND → VALIDATE

- Primary dataset: Plastic Road Lens injection-moulding data (1,451 lenses, 13 parameters, 4 quality classes).
- External validation: SECOM semiconductor data (1,567 wafers, 590 sensors), kept fully separate and never merged.
- Six models are compared: Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost and MLP.
- Explanations use SHAP. The recommendation engine is constrained and data-supported.
- The GUI is a Streamlit app.

The full research report (abstract → references) is in **[REPORT.md](REPORT.md)**.

## Headline results (from actual runs, seed 42)
| | Result |
|---|---|
| Best model, Plastic Lens | Random Forest (CV macro-F1 0.949, tied with XGBoost 0.949). Test: accuracy 0.931, macro-F1 0.929, ROC-AUC 0.988 |
| Top SHAP features | cycle_time, plasticizing_time, fill_time, injection_pressure_peak (model associations, not causes) |
| Recommendation (233 test lenses) | mean P(Target) 2.4 % → 54.1 %, P(Waste) 29.8 % → 8.6 %, median change 2.5 % (model-predicted) |
| Best model, SECOM | Random Forest (CV ROC-AUC 0.706, tied with XGBoost 0.709). Test ROC-AUC 0.727, Fail-F1 0.25 at the out-of-fold threshold |
| Generalisation | The framework transfers. Performance does not: SECOM is much harder. RF and XGBoost are the most consistent models |

## Run it
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_pipeline.py          # ~6 min: EDA, tuning, selection, SHAP, recommendation, SECOM
streamlit run app.py            # opens the GUI in the browser
```
The trained models and results are already included, so `streamlit run app.py` works right away.
Re-run `run_pipeline.py` to reproduce everything from the raw data. Optional:
`python make_notebooks.py` rebuilds the notebooks, which you can then open in Jupyter or VS Code.

Tested with Python 3.12 on Linux. Exact package versions are in `requirements.txt`.

## Project structure
```
data/raw/            plastic_lens.csv, SECOM_clean.csv (+ official secom.data / labels / names)
data/processed/      plastic_train.csv, plastic_test.csv (the exact 80/20 split)
notebooks/           01_data_exploration … 05_external_validation (executed, with outputs)
src/
  config.py          paths, seed, labels, controllable-parameter assumption
  data_loader.py     loading; builds SECOM_clean.csv from the UCI files
  preprocessing.py   validation, IQR outliers, split, leakage-safe pipelines (incl. SECOM)
  eda.py             all EDA figures/tables
  models.py          six models, search spaces, RandomizedSearchCV
  evaluation.py      metrics, confusion matrices, ROC curves
  experiment.py      common comparison protocol, selection rule, OOF threshold tuning
  explainability.py  SHAP (permutation), permutation importance, plain-language text
  recommendation.py  constrained process-recommendation engine
  external_validation.py  SECOM experiment
models/              best_model.pkl, preprocessing_pipeline.pkl, plastic_all_models.pkl, secom_best_model.pkl
results/             model_comparison.csv, primary_results.csv, external_validation_results.csv,
                     binary_waste_results.csv, secom_model_comparison.csv, recommendation_*.csv,
                     *_shap_importance.csv, summary.json, run_log.txt
reports/figures/     EDA, confusion matrices, ROC, SHAP plots
reports/tables/      ranges, outliers, correlation, ANOVA, class-wise means
app.py               Streamlit GUI (9 pages)
run_pipeline.py      end-to-end experiment
REPORT.md            research report
```

## Reproducibility
- Seed 42 everywhere: split, CV folds, searches, models, SHAP sampling and the recommender.
- Stratified 80/20 split. All tuning and model selection use stratified 5-fold CV on the training set only.
- The test set is used once per model, for reporting.
- Scalers, imputers and feature selection are fitted inside pipelines, so there is no leakage.
- Model selection rule: highest CV macro-F1 (SECOM: CV ROC-AUC). Models within 0.005 are treated as tied, and the tie is broken by CV ROC-AUC (SECOM: CV PR-AUC).

## Dataset sources
- Plastic Road Lens: https://github.com/airtlab/machine-learning-for-quality-prediction-in-plastic-injection-molding (Polenta et al., *Information* 2022, 13, 272)
- SECOM: https://archive.ics.uci.edu/dataset/179/secom

## Important
Recommendations are **model-predicted lower-risk settings**. They are not guaranteed or causal, and they must be validated on the physical process.
