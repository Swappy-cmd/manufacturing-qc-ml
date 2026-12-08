# Intelligent Manufacturing Quality Control Using Predictive and Prescriptive Machine Learning
### Comparative ML-Based Defect Prediction, Explainability and Process Recommendation

*Undergraduate AIML research project. Every number in this report comes from `python run_pipeline.py`
(seed 42). Raw outputs are in `results/` and figures are in `reports/figures/`.*

---

## 1. Abstract
We build and evaluate a reproducible framework for quality control in manufacturing with four
stages: **predict → explain → recommend → validate**. On the public Plastic Road Lens
injection-moulding dataset (1,451 lenses, 13 process parameters, 4 quality classes), six classifiers
are tuned with the same stratified 5-fold cross-validation protocol. Random Forest is selected by
cross-validated macro-F1 (0.9485 ± 0.0125; XGBoost 0.9493 ± 0.0092 is statistically tied) and reaches
**93.1 % accuracy, 0.929 macro-F1 and 0.988 macro ROC-AUC** on a held-out test set. SHAP shows that
cycle time, plasticizing time, filling time and peak injection pressure dominate the model's
decisions. A constrained, data-supported search for process settings raises the mean model-predicted
P(Target) from 2.4 % to 54.1 % and lowers mean P(Waste) from 29.8 % to 8.6 % across the 233 test
lenses that were not predicted as Target. The median parameter change is 2.5 %. These are model
predictions only, not verified physical outcomes. The same framework, applied separately to the SECOM
semiconductor dataset (590 sensors, 6.6 % failures), gives much weaker results (CV ROC-AUC ≈ 0.60–0.71,
test F1 for the Fail class ≤ 0.25). So the methodology transfers as a workflow, but predictive quality
depends strongly on the domain and the data.

## 2. Introduction
Injection moulding produces large numbers of parts per hour, and the quality of each part depends on
dozens of interacting machine parameters. Quality checks often happen after production (for example,
photometric testing of lenses), so bad parts are found only after material, energy and machine time
have been spent. Machine-learning models trained on process data can estimate quality during
production. Explainability and recommendation make such a model useful to an operator.

## 3. Motivation
A prediction alone ("this part is probably Waste") is not actionable. Operators need to know **why**
the model thinks so and **what they could change**. They also need to know whether the approach still
works outside the single dataset it was developed on.

## 4. Problem Statement
Given the 13 process parameters recorded by an injection-moulding machine for one road lens:
(a) predict its quality class; (b) explain which parameters drive that prediction; (c) propose a
nearby, realistic parameter setting that the model predicts is more likely to reach Target quality;
and (d) test whether the same comparative ML + explainability methodology remains useful on an
independent manufacturing dataset.

## 5. Research Questions
- **RQ1** Which classifier gives the best quality prediction on the Plastic Road Lens dataset?
- **RQ2** Which process parameters most influence the model's predictions?
- **RQ3** Can the selected model recommend feasible settings that improve predicted quality?
- **RQ4** Does the ML + XAI framework generalise to a different domain (SECOM)?

## 6. Objectives
1. Validate, clean and explore the data without leakage.
2. Tune and compare six model families under one protocol and select a model from CV evidence.
3. Explain the selected model globally and locally with SHAP. Cross-check the result with permutation importance.
4. Build a constrained recommendation engine with range and data-support checks.
5. Deliver an interactive Streamlit GUI.
6. Run an external validation on SECOM, kept fully separate from the main dataset.

## 7. Literature Review
*(Only sources the team has verified are listed. Extend this section with further papers after reading them.)*
- **Polenta et al. (2022)** released the Plastic Road Lens dataset. They compared KNN, Decision Tree,
  Random Forest, Gradient Boosted Trees, SVM and MLP using stratified 5-fold CV in RapidMiner. We use
  the same data with a different model set (Logistic Regression and XGBoost replace KNN and GBT), a
  hold-out test set, explainability and recommendation.
- **SECOM (McCann & Johnston, 2008, UCI)** is a widely used semiconductor process dataset. It is known
  to be difficult because it has many noisy or redundant sensors, missing values and few failures.
- **SHAP (Lundberg & Lee, 2017)** attributes a model output to its input features using Shapley values.
  It is used here in its model-agnostic permutation form.
- **Random Forest (Breiman, 2001)** and **XGBoost (Chen & Guestrin, 2016)** are the two ensemble tree
  methods compared. scikit-learn (Pedregosa et al., 2011) provides the remaining models and the pipelines.

## 8. Research Gap
We do **not** claim to be the first to use ML or SHAP for manufacturing quality. The contribution is
practical. It is a single reproducible pipeline that (i) compares six classifiers under the same CV and
tuning budget, (ii) selects the model with a pre-declared rule rather than test-set accuracy, (iii)
combines prediction with SHAP explanations, (iv) adds a *constrained* recommendation step with
data-support checks, and (v) reports an honest external validation on a different domain.

## 9. Dataset Description
**Primary – Plastic Road Lens** (`data/raw/plastic_lens.csv`, source:
github.com/airtlab/machine-learning-for-quality-prediction-in-plastic-injection-molding). There are
1,451 lenses from five production days (Sept 2019 – May 2020) made on an Engel E-MAC 310/100 machine.
The 13 numeric parameters are melt and mold temperature, filling, plasticizing and cycle time, closing
force and clamping-force peak, torque peak and mean, back-pressure and injection-pressure peaks, screw
position at the end of hold, and shot volume. The label comes from the lens's general uniformity U0
(UNI EN 13201-2:2016):

| Label | Class | Definition | Samples |
|---|---|---|---|
| 1 | Waste | U0 < 0.40 (non-compliant) | 370 |
| 2 | Acceptable | 0.40 ≤ U0 < 0.45 | 406 |
| 3 | Target | 0.45 ≤ U0 ≤ 0.50 (company target) | 310 |
| 4 | Inefficient | U0 > 0.50 (wastes resources) | 365 |

*Note: the repository readme lists 360 Inefficient samples, but the CSV contains 365. All 1,451 rows are
used.*

**External – SECOM** (UCI dataset 179). There are 1,567 wafers × 590 anonymised sensor features, with a
Pass/Fail label and a timestamp (19 Jul – 17 Oct 2008). 104 wafers failed (6.6 %). 4.5 % of all cells
are missing, 538 features have at least one missing value, 28 features are more than 50 % missing, and
116 are constant. `SECOM_clean.csv` is built from the official files by `src/data_loader.py`. That
script only joins the files and converts types; there is no imputation at that stage.

## 10. Data Preprocessing
Plastic Road Lens validation found **0 missing values, 0 duplicate rows and only numeric features**,
and the labels match the published definitions.
- **Outliers** (IQR rule, `reports/tables/plastic_outliers_iqr.csv`) are *kept*. Outlying rows are
  concentrated in particular classes (Inefficient 278, Waste 215, Target 106, Acceptable 46 rows with
  at least one IQR outlier). This suggests the outliers carry quality information and are not sensor
  errors, so removing them would bias the data.
- **Scaling.** A StandardScaler sits *inside* the pipeline for Logistic Regression, SVM and MLP, so it
  is re-fitted on each CV training fold. Tree models use raw values.
- **Encoding.** No categorical features. Labels 1–4 are re-indexed to 0–3 in the same order.
- **Class imbalance** is mild (310–406 per class), so no resampling is used and macro metrics are reported.
- **SECOM pipeline** (all steps are fitted inside each training fold): drop features with more than
  50 % missing values → median imputation → remove constant features → standardise → keep the 40 best
  features by ANOVA-F. Class weighting is set to `balanced` (XGBoost uses `scale_pos_weight` = 14.1).

## 11. Exploratory Data Analysis
Figures: `reports/figures/plastic_01…07_*.png`.
- The classes are roughly balanced (fig. 01).
- **Cycle time separates the classes almost perfectly** (ANOVA F = 12,734). Waste and Acceptable lenses
  sit around 74.8 s, while Target and Inefficient lenses sit around 75.6–75.8 s (fig. 03). Cycle time
  is usually a near-constant machine setting, so this gap most likely reflects **different production
  runs/days** rather than a direct physical effect of 1 s of cycle time. This is an important
  confounder (see Limitations).
- The next most discriminative features are injection-pressure peak (F = 376), mold temperature (369),
  fill time (319) and shot volume (261).
- Strong correlations exist, for example between closing force and clamping-force peak, and between
  torque peak and torque mean (fig. 04). This matters for interpreting importance values (§16).
- Inefficient lenses show a bimodal fill time (≈ 6.2 s and ≈ 11 s) and the highest mold temperatures.

## 12. Methodology
```
Raw data → validation → EDA → stratified 80/20 split (seed 42)
        → per-model Pipeline(preprocessing → classifier)
        → RandomizedSearchCV (15 configs, stratified 5-fold, TRAINING SET ONLY)
        → model selection from CV scores → single test-set evaluation
        → SHAP + permutation importance → constrained recommendation → Streamlit GUI
SECOM: separate pipeline, same six model families, same protocol → external-validation table
```

## 13. ML Models
Logistic Regression (L1/L2/elastic-net, saga), Decision Tree, Random Forest, SVM (RBF/linear,
probability outputs), XGBoost (`hist`) and MLP (early stopping). Search spaces are in `src/models.py`.

## 14. Experimental Setup
- Split: 1,160 training / 291 test samples, stratified (test: 74 / 82 / 62 / 73 per class).
- CV: StratifiedKFold(5, shuffle, seed 42), identical for every model.
- Tuning: RandomizedSearchCV with 15 iterations per model. Scored on macro-F1, macro OvR ROC-AUC,
  accuracy, macro precision and macro recall, and refitted on macro-F1.
- **Selection rule (declared before looking at test results).** Choose the highest CV macro-F1. Models
  within 0.005 of the best are treated as tied, and the tie is broken by CV ROC-AUC. SECOM uses CV
  ROC-AUC as the primary metric because 0.5-threshold F1 is unstable at a 6.6 % positive rate. Ties on
  SECOM are broken by CV PR-AUC.
- Environment: Python 3.12, scikit-learn 1.9.1, XGBoost 3.4.1, SHAP 0.54.1, Streamlit 1.67.0, on a
  laptop CPU. The full pipeline runs in about 6 minutes.

## 15. Model Evaluation (RQ1)
Held-out test set, 4 classes (`results/model_comparison.csv`):

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV macro-F1 (± std) | Train time (s) |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.828 | 0.845 | 0.829 | 0.829 | 0.949 | 0.867 ± 0.036 | 0.06 |
| Decision Tree | 0.921 | 0.922 | 0.920 | 0.920 | 0.960 | 0.928 ± 0.024 | 0.004 |
| **Random Forest (selected)** | **0.931** | **0.932** | **0.928** | **0.929** | **0.988** | 0.949 ± 0.013 | 0.30 |
| SVM | 0.921 | 0.925 | 0.919 | 0.920 | 0.984 | 0.921 ± 0.030 | 0.08 |
| XGBoost | 0.935 | 0.936 | 0.932 | 0.933 | 0.987 | 0.949 ± 0.009 | 0.15 |
| MLP | 0.924 | 0.925 | 0.922 | 0.923 | 0.976 | 0.913 ± 0.034 | 0.20 |

(Precision, recall and F1 are macro averages. ROC-AUC is macro one-vs-rest.)

**Selection.** Random Forest (CV macro-F1 0.9485) and XGBoost (0.9493) differ by 0.0008, much less than
their CV standard deviations. Under the declared rule they are tied, and Random Forest wins on CV
ROC-AUC (0.9893). On the test set, XGBoost is marginally higher in F1 (0.933 vs 0.929) and Random
Forest is marginally higher in ROC-AUC (0.988 vs 0.987). **The honest answer to RQ1 is that the two
ensemble tree methods perform best and are practically indistinguishable.** Linear Logistic Regression
is clearly weakest, which shows that the class boundaries are non-linear.

Confusion matrix of the selected model (rows = actual Waste / Acceptable / Target / Inefficient):
`[[68,6,0,0],[2,79,1,0],[0,0,54,8],[0,0,3,70]]`. All errors are between neighbouring quality levels:
Waste is confused with Acceptable, and Target with Inefficient. No Waste lens is predicted as
Target or Inefficient.

**Secondary binary experiment (Waste vs Non-waste).** Waste is the only class that fails the standard,
so a binary defect detector is a scientifically justified variant. XGBoost and Random Forest tie
(CV F1 0.951 / 0.956), and XGBoost is selected on CV ROC-AUC. On the test set: Waste F1 0.951, recall
0.919, ROC-AUC 0.997 (Random Forest: F1 0.966, ROC-AUC 0.995). See `results/binary_waste_results.csv`.

## 16. SHAP Explainability (RQ2)
SHAP (permutation algorithm, 100 background samples from the training set) is applied to the selected
model's `predict_proba` on all 291 test lenses. Values are therefore in probability units.

| Rank | Overall mean \|SHAP\| | For P(Waste) | For P(Target) |
|---|---|---|---|
| 1 | cycle_time 0.098 | cycle_time 0.113 | cycle_time 0.111 |
| 2 | plasticizing_time 0.066 | injection_pressure_peak 0.072 | fill_time 0.068 |
| 3 | fill_time 0.048 | plasticizing_time 0.051 | plasticizing_time 0.032 |
| 4 | injection_pressure_peak 0.044 | fill_time 0.051 | mold_temp 0.024 |
| 5 | closing_force 0.035 | closing_force 0.035 | closing_force 0.022 |

Permutation importance (drop in test macro-F1 when a feature is shuffled) ranks injection-pressure
peak first (0.068), then clamping-force peak (0.032) and closing force (0.030). Cycle time comes only
5th (0.007). The two methods disagree because of **correlated features**. When cycle time is shuffled,
the forest can recover much of the same information from correlated parameters, so permutation
importance under-states it. SHAP, by contrast, credits the feature the model actually uses.

**Interpretation.** These are *model associations*, not causal effects. In particular, the dominance
of cycle time is consistent with the confounding by production run noted in the EDA. Calling cycle time
"the cause" of quality is not supported by this dataset.

## 17. Recommendation Method (RQ3)
For the current setting x₀, the engine maximises

  **Score(x) = P(Target|x) − α·P(Waste|x) − β·mean_j |x_j − x₀_j| / range_j**   (α = 1, β = 0.2)

over the *controllable* parameters. By assumption these are melt and mold temperature, fill,
plasticizing and cycle time, closing force and shot volume. Measured responses (peaks, torques, screw
position) are held fixed. This list is configurable in the GUI.

A candidate is **rejected** unless:
1. every value lies inside the observed training range;
2. its nearest-neighbour distance to the training data (standardised space) is within the 95th
   percentile of training nearest-neighbour distances (2.23). This keeps recommendations inside the
   region where the model has evidence and prevents it from exploiting unrealistic combinations.

The search samples 1,500 points uniformly in the controllable box and 1,500 Gaussian points around the
current setting, then runs two rounds of shrinking local refinement around the best feasible candidate.
No test labels are used.

**Results.** We ran the engine on the 233 test lenses that the model did *not* already predict as Target.

| | Before | After (model-predicted) |
|---|---|---|
| Mean P(Waste) | 29.8 % | 8.6 % |
| Mean P(Target) | 2.4 % | 54.1 % |
| Predicted class = Target | 0 % | 79.4 % |

Recommendations improved the score for 97.0 % of these lenses, with a median mean absolute parameter
change of 2.5 %. **Showcase** (the test lens with the highest predicted Waste risk): P(Waste) fell
from 98.8 % to 17.0 % and P(Target) rose from 0.0 % to 66.9 %. The recommended changes were fill time
−7.0 %, plasticizing time +13.4 %, closing force −0.8 %, cycle time +0.26 %, and less than 1 % change
in the other parameters (`results/recommendation_showcase.csv`).

**Caveat.** These improvements are *model-predicted lower-risk settings*. They are hypotheses that
need trials on the physical machine. Because the model may have learned production-run effects (§11),
a predicted improvement can be optimistic.

## 18. External Validation (RQ4)
SECOM is handled with its own pipeline, the same six model families and the same CV and tuning
protocol. It is never merged with the lens data. The split is 1,253 training / 314 test wafers (21
failures in the test set).

| Model | Plastic F1 (macro) | Plastic ROC-AUC | SECOM CV ROC-AUC (± std) | SECOM test ROC-AUC | SECOM Fail-F1 @0.5 | SECOM Fail-F1 @OOF threshold |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.829 | 0.949 | 0.672 ± 0.027 | 0.743 | 0.218 | 0.235 |
| Decision Tree | 0.920 | 0.960 | 0.602 ± 0.063 | 0.610 | 0.155 | 0.171 |
| Random Forest | 0.929 | 0.988 | 0.706 ± 0.017 | 0.727 | 0.111 | 0.253 |
| SVM | 0.920 | 0.984 | 0.691 ± 0.034 | 0.755 | 0.000 | 0.241 |
| XGBoost | 0.933 | 0.987 | 0.709 ± 0.017 | 0.688 | 0.150 | 0.170 |
| MLP | 0.923 | 0.976 | 0.643 ± 0.074 | 0.730 | 0.000 | 0.213 |

The "OOF threshold" is the decision threshold that maximised F1 on out-of-fold *training*
predictions, so no test data is used to choose it. Random Forest is again selected (tied with XGBoost
on CV ROC-AUC and better on CV PR-AUC: 0.221 vs 0.164). At its tuned threshold of 0.28 it catches 12
of 21 failing wafers (recall 0.57), with a precision of 0.16.

Discussion:
- **Consistent models.** Random Forest and XGBoost rank 1st–2nd by CV on *both* datasets. The Decision
  Tree is strong on lenses but last on SECOM. A single tree overfits noisy, high-dimensional sensors.
- **Domain sensitivity.** Every model drops from ROC-AUC around 0.95–0.99 to around 0.60–0.75. SECOM has
  590 anonymised sensors, 116 constant and 28 mostly missing, against 104 failures. The signal-to-noise
  ratio is far lower.
- **Imbalance.** At the default 0.5 threshold, SVM and MLP never predict "Fail" (F1 = 0), even though
  their ROC-AUC is reasonable. Threshold tuning on out-of-fold training data is needed. This shows why
  accuracy (SVM: 93.3 %) is misleading here.
- **Test vs CV.** SVM and Logistic Regression score higher on the test set than in CV, while XGBoost
  scores lower. With only 21 test failures, test ROC-AUC has high variance, which is why selection
  uses CV.
- **SHAP on SECOM.** The most influential selected sensors are F103, F059, F021, F455, F213 and F247.
  Their physical meaning is anonymised, so no process recommendation is built for SECOM.

**Answer to RQ4.** The *framework* generalises: the same leakage-safe comparison, CV-based selection
and SHAP workflow runs unchanged, and the ensemble tree models stay the most reliable. *Predictive
performance* does not generalise. SECOM is a much harder problem, and no algorithm is universally best.

## 19. Results Summary
| RQ | Finding |
|---|---|
| RQ1 | Random Forest ≈ XGBoost (test macro-F1 0.929 / 0.933, ROC-AUC 0.988 / 0.987). RF is selected by the declared CV rule. |
| RQ2 | Cycle time, plasticizing time, fill time and injection-pressure peak dominate (associations only; cycle time is probably confounded by production run). |
| RQ3 | Yes, under the model. Mean P(Target) 2.4 % → 54.1 % and P(Waste) 29.8 % → 8.6 % with a median 2.5 % parameter change, inside data-supported bounds. |
| RQ4 | The methodology transfers. Performance does not (SECOM CV ROC-AUC ≤ 0.71). RF and XGBoost are the most consistent models. |

## 20. Discussion
Because the lens dataset is nearly separable for tree ensembles, the main risk is not under-fitting.
The risk is that the model learns *which production run* a lens came from instead of process physics.
The cycle-time evidence points that way. A stricter evaluation would hold out entire production days,
but the public CSV does not include the day label. The recommendation engine's data-support constraint
limits how far its suggestions can stray into unseen regions. Even so, the size of the predicted
improvement should be read as an upper bound.

## 21. Limitations
1. Public datasets may not represent every industrial environment.
2. Model predictions do not establish causal relationships.
3. Recommendations are model-based and need physical validation.
4. The Plastic Road Lens dataset is small (1,451 lenses from one machine and one product), and its
   classes may be confounded with production day.
5. SECOM has many features and missing values, and only 104 failures.
6. There is a domain shift between injection moulding and semiconductor manufacturing.
7. External validation does not mean the lens process parameters transfer between domains.
8. The set of controllable parameters is an assumption. The dataset does not specify machine set-points.
9. The SECOM split is random, not chronological, so performance under temporal drift is not measured.

## 22. Conclusion
A reproducible predict → explain → recommend → validate framework was built and evaluated. On the
primary dataset, ensemble tree models predict four quality levels with about 93 % accuracy and 0.99
ROC-AUC. SHAP identifies the parameters the model relies on, and a constrained search produces
small, data-supported setting changes with large *predicted* quality gains. External validation on
SECOM shows that the workflow transfers but performance depends strongly on the domain, which is the
expected and honest outcome.

## 23. Future Work
- Validate recommendations with physical trials, or use data that includes production-day/batch IDs
  and evaluate with group-wise CV.
- Use causal or interventional data (designed experiments) to separate association from effect.
- Calibrate probabilities and quantify uncertainty for recommendations.
- Use chronological splits and drift monitoring for SECOM. Try better imbalance handling (cost-sensitive
  learning, SMOTE inside folds).
- Track model and data versions (e.g. MLflow) when deploying the model.

## 24. References
1. Polenta, A.; Tomassini, S.; Falcionelli, N.; Contardo, P.; Dragoni, A.F.; Sernani, P. *A Comparison of
   Machine Learning Techniques for the Quality Classification of Molded Products.* Information 2022,
   13(6), 272. https://doi.org/10.3390/info13060272
2. McCann, M.; Johnston, A. *SECOM* [Dataset]. UCI Machine Learning Repository, 2008.
   https://archive.ics.uci.edu/dataset/179/secom
3. Lundberg, S.M.; Lee, S.-I. *A Unified Approach to Interpreting Model Predictions.* Advances in Neural
   Information Processing Systems 30 (NeurIPS 2017).
4. Breiman, L. *Random Forests.* Machine Learning 45, 5–32 (2001).
5. Chen, T.; Guestrin, C. *XGBoost: A Scalable Tree Boosting System.* Proc. 22nd ACM SIGKDD (2016).
6. Pedregosa, F. et al. *Scikit-learn: Machine Learning in Python.* JMLR 12, 2825–2830 (2011).
