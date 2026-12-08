"""Intelligent Manufacturing Quality Control - Streamlit GUI.

Run:  streamlit run app.py      (after `python run_pipeline.py` has produced the artefacts)
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (CLASS_NAMES, DATA_PROCESSED, DEFAULT_CONTROLLABLE, FEATURE_UNITS, FIG_DIR,
                        MODELS_DIR, RESULTS_DIR, TABLE_DIR, TARGET_IDX, WASTE_IDX)
from src.data_loader import load_plastic
from src.explainability import plain_language, shap_explainer
from src.recommendation import ProcessRecommender

st.set_page_config(page_title="Intelligent Manufacturing Quality Control", page_icon="🏭", layout="wide")
COLORS = {"Waste": "#d1495b", "Acceptable": "#edae49", "Target": "#00798c", "Inefficient": "#6c757d"}
NOTE = ("All probabilities and recommendations are **model-predicted**. They describe what the "
        "trained model associates with each quality class - not proven cause and effect - and must "
        "be validated on the real machine before use.")


# ------------------------------------------------------------------ loading
@st.cache_resource
def load_artifacts():
    best = joblib.load(MODELS_DIR / "best_model.pkl")
    all_models = joblib.load(MODELS_DIR / "plastic_all_models.pkl")
    summary = json.loads((RESULTS_DIR / "summary.json").read_text())
    return best, all_models, summary


@st.cache_data
def load_tables():
    tr = pd.read_csv(DATA_PROCESSED / "plastic_train.csv")
    te = pd.read_csv(DATA_PROCESSED / "plastic_test.csv")
    sh = np.load(RESULTS_DIR / "plastic_shap_test.npz", allow_pickle=True)
    return tr, te, {k: sh[k] for k in sh.files}


@st.cache_resource
def get_explainer(_model, model_name):
    tr, _, _ = load_tables()
    return shap_explainer(_model.predict_proba, tr.drop(columns="label"), 60)


def fig(name, caption=None):
    p = FIG_DIR / name
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")
    else:
        st.info(f"Figure {name} not generated yet - run `python run_pipeline.py`.")


def proba_bar(p):
    d = pd.DataFrame({"Class": CLASS_NAMES, "Probability": p})
    f = px.bar(d, x="Class", y="Probability", color="Class", color_discrete_map=COLORS,
               range_y=[0, 1], text=d.Probability.map(lambda v: f"{v:.1%}"))
    f.update_layout(showlegend=False, height=320, margin=dict(t=10, b=10))
    return f


try:
    BEST, ALL_MODELS, SUMMARY = load_artifacts()
    TRAIN, TEST, SHAP = load_tables()
except FileNotFoundError:
    st.error("Model artefacts not found. Run `python run_pipeline.py` first, then reload.")
    st.stop()

BEST_NAME = SUMMARY["primary_selection"]["best"]
FEATS = [c for c in TRAIN.columns if c != "label"]
X_TRAIN = TRAIN[FEATS]

st.sidebar.title("🏭 Quality Control")
page = st.sidebar.radio("Page", ["Home", "Dataset Overview", "EDA", "Model Comparison",
                                 "Quality Prediction", "SHAP Explainability",
                                 "Process Recommendation", "External Validation",
                                 "About / Research Methodology"])
st.sidebar.caption(f"Selected model: **{BEST_NAME}**")


def param_inputs(key: str, default: pd.Series):
    vals = {}
    cols = st.columns(3)
    for i, f in enumerate(FEATS):
        lo, hi = float(X_TRAIN[f].min()), float(X_TRAIN[f].max())
        vals[f] = cols[i % 3].slider(f"{f} [{FEATURE_UNITS[f]}]", lo, hi, float(np.clip(default[f], lo, hi)),
                                     step=(hi - lo) / 200, format="%.3f", key=f"{key}_{f}")
    return pd.Series(vals)


# ------------------------------------------------------------------ pages
if page == "Home":
    st.title("Intelligent Manufacturing Quality Control")
    st.subheader("Comparative ML-Based Defect Prediction, Explainability and Process Recommendation")
    c = st.columns(4)
    c[0].metric("Primary dataset", "Plastic Road Lens", f"{SUMMARY['plastic_validation']['n_rows']} lenses")
    c[1].metric("Models compared", "6")
    row = pd.read_csv(RESULTS_DIR / "model_comparison.csv").set_index("Model").loc[BEST_NAME]
    c[2].metric("Best model (CV macro-F1)", BEST_NAME, f"test macro-F1 {row['F1']:.3f}")
    if "secom" in SUMMARY:
        c[3].metric("External validation", "SECOM", f"best: {SUMMARY['secom']['best_name']}")
    st.markdown("""
**Workflow:** PREDICT → EXPLAIN → RECOMMEND → VALIDATE

1. **Predict** the quality class (Waste / Acceptable / Target / Inefficient) of an injection-moulded
   road lens from 13 machine process parameters.
2. **Explain** each prediction with SHAP: which parameters pushed the model towards each class.
3. **Recommend** a nearby, data-supported setting that the model predicts has a higher P(Target)
   and lower P(Waste).
4. **Validate** the same comparative ML/XAI framework on an unrelated manufacturing dataset (SECOM).
""")
    st.warning(NOTE)

elif page == "Dataset Overview":
    st.title("Dataset Overview - Plastic Road Lens (primary)")
    df = load_plastic()
    v = SUMMARY["plastic_validation"]
    c = st.columns(4)
    c[0].metric("Samples", v["n_rows"]); c[1].metric("Features", v["n_features"])
    c[2].metric("Missing cells", v["missing_cells"]); c[3].metric("Duplicate rows", v["duplicate_rows"])
    st.markdown("Source: Polenta et al., *Information* 2022, 13(6), 272 - 1451 lenses made by iGuzzini "
                "Illuminazione on an Engel E-MAC 310/100 machine. Classes are defined from the general "
                "uniformity U0 of the lens (UNI EN 13201-2:2016).")
    st.table(pd.DataFrame({"Label": [1, 2, 3, 4], "Class": CLASS_NAMES,
                           "Definition": ["U0 < 0.4 (non-compliant)", "0.4 ≤ U0 < 0.45",
                                          "0.45 ≤ U0 ≤ 0.5 (company target)", "U0 > 0.5 (over-uses resources)"],
                           "Samples": [v["labels"][str(k)] if str(k) in v["labels"] else v["labels"][k] for k in (1, 2, 3, 4)]}))
    st.dataframe(df.head(50), width="stretch")
    st.subheader("Parameter ranges")
    st.dataframe(pd.read_csv(TABLE_DIR / "plastic_parameter_ranges.csv", index_col=0), width="stretch")
    st.subheader("IQR outliers (reported, not removed)")
    st.dataframe(pd.read_csv(TABLE_DIR / "plastic_outliers_iqr.csv", index_col=0), width="stretch")

elif page == "EDA":
    st.title("Exploratory Data Analysis")
    t = st.tabs(["Classes", "Distributions", "By class", "Correlation", "Feature vs target", "Pairs"])
    with t[0]: fig("plastic_01_class_distribution.png")
    with t[1]: fig("plastic_02_histograms.png")
    with t[2]:
        fig("plastic_03_boxplots_by_class.png"); fig("plastic_07_violin_top4.png")
        st.dataframe(pd.read_csv(TABLE_DIR / "plastic_classwise_means.csv", index_col=0), width="stretch")
    with t[3]: fig("plastic_04_correlation.png")
    with t[4]:
        fig("plastic_05_anova_feature_vs_class.png")
        st.dataframe(pd.read_csv(TABLE_DIR / "plastic_anova_feature_vs_class.csv"), width="stretch")
    with t[5]: fig("plastic_06_pairplot_top4.png")

elif page == "Model Comparison":
    st.title("Model Comparison (4-class, held-out test set)")
    mc = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    st.dataframe(mc.style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV macro-F1"],
                                        color="#cde8e5"), width="stretch")
    st.success(SUMMARY["primary_selection"]["why"])
    st.caption("Selection uses cross-validated macro-F1 on the training set only; the test set is used once for reporting.")
    m = mc.melt(id_vars="Model", value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
    st.plotly_chart(px.bar(m, x="Model", y="value", color="variable", barmode="group", range_y=[0, 1]),
                    width="stretch")
    c = st.columns(2)
    with c[0]: fig("plastic_confusion_best.png")
    with c[1]: fig("plastic_roc_curves.png")
    pick = st.selectbox("Confusion matrix for", list(ALL_MODELS))
    fig(f"plastic_cm_{pick.lower().replace(' ', '_')}.png")
    with st.expander("Tuned hyper-parameters and CV details"):
        st.dataframe(pd.read_csv(RESULTS_DIR / "primary_results.csv"), width="stretch")
    with st.expander("Secondary experiment: Waste vs Non-waste (binary)"):
        st.write(SUMMARY["binary_selection"]["why"])
        st.dataframe(pd.read_csv(RESULTS_DIR / "binary_waste_results.csv"), width="stretch")
        fig("plastic_binary_confusion_best.png")

elif page == "Quality Prediction":
    st.title("Quality Prediction")
    model_name = st.selectbox("Model", list(ALL_MODELS), index=list(ALL_MODELS).index(BEST_NAME))
    model = ALL_MODELS[model_name]
    start = st.selectbox("Start from", ["Training median", "A test-set sample"])
    default = X_TRAIN.median() if start == "Training median" else \
        TEST[FEATS].iloc[st.number_input("Test row", 0, len(TEST) - 1, 0)]
    x = param_inputs("pred", default)
    p = model.predict_proba(x.to_frame().T)[0]
    k = int(p.argmax())
    c = st.columns(4)
    c[0].metric("Predicted class", CLASS_NAMES[k]); c[1].metric("Confidence", f"{p[k]:.1%}")
    c[2].metric("Waste risk P(Waste)", f"{p[WASTE_IDX]:.1%}"); c[3].metric("P(Target)", f"{p[TARGET_IDX]:.1%}")
    st.plotly_chart(proba_bar(p), width="stretch")
    st.caption(f"Model used: {model_name}. Sliders are limited to the observed training range. {NOTE}")

elif page == "SHAP Explainability":
    st.title("SHAP Explainability")
    st.markdown(f"Explanations of **{BEST_NAME}**. SHAP values are in probability units: how much each "
                "parameter moved the model's predicted probability away from its average. "
                "They show **model association, not causation**.")
    t = st.tabs(["Global", "Local (test sample)"])
    with t[0]:
        fig("plastic_shap_global_by_class.png")
        c = st.columns(2)
        with c[0]: fig("plastic_shap_summary_waste.png"); fig("plastic_shap_bar_waste.png")
        with c[1]: fig("plastic_shap_summary_target.png"); fig("plastic_shap_bar_target.png")
        st.subheader("Permutation importance (drop in test macro-F1 when a feature is shuffled)")
        st.dataframe(pd.read_csv(RESULTS_DIR / "plastic_permutation_importance.csv"), width="stretch")
    with t[1]:
        i = st.number_input("Test-set observation", 0, len(TEST) - 1, 0)
        cls = st.selectbox("Explain probability of", CLASS_NAMES, index=WASTE_IDX)
        ci = CLASS_NAMES.index(cls)
        vals = SHAP["values"][i, :, ci]
        p = BEST.predict_proba(TEST[FEATS].iloc[[i]])[0]
        c = st.columns(3)
        c[0].metric("Prediction", CLASS_NAMES[int(p.argmax())])
        c[1].metric(f"P({cls})", f"{p[ci]:.1%}")
        c[2].metric("Actual label", CLASS_NAMES[int(TEST['label'].iloc[i])])
        d = pd.DataFrame({"feature": SHAP["feature_names"], "value": SHAP["data"][i], "shap": vals})
        d = d.reindex(d.shap.abs().sort_values().index)
        f = go.Figure(go.Bar(x=d.shap, y=[f"{a} = {b:.3g}" for a, b in zip(d.feature, d.value)],
                             orientation="h", marker_color=np.where(d.shap > 0, "#d1495b", "#00798c")))
        f.update_layout(height=460, xaxis_title=f"SHAP value for P({cls})", margin=dict(t=10))
        st.plotly_chart(f, width="stretch")

        class _Row:  # light adaptor for plain_language()
            values, data, feature_names = vals, SHAP["data"][i], list(SHAP["feature_names"])
        for s in plain_language(_Row, cls):
            st.write("• " + s)

elif page == "Process Recommendation":
    st.title("Process Recommendation")
    st.markdown("Searches for a **nearby, data-supported** setting that the model predicts has higher "
                "P(Target) and lower P(Waste).  \n"
                "`Score = P(Target) − α·P(Waste) − β·mean normalised change`")
    c = st.columns(3)
    alpha = c[0].slider("α (Waste penalty)", 0.0, 3.0, 1.0, 0.1)
    beta = c[1].slider("β (change penalty)", 0.0, 1.0, 0.2, 0.05)
    ctrl = c[2].multiselect("Controllable parameters", FEATS, DEFAULT_CONTROLLABLE)
    p_test = BEST.predict_proba(TEST[FEATS])
    default_row = int(np.argmax(p_test[:, WASTE_IDX]))
    i = st.number_input("Start from test-set row (default = highest predicted waste risk)", 0, len(TEST) - 1, default_row)
    with st.expander("Edit current process settings"):
        x0 = param_inputs("rec", TEST[FEATS].iloc[i])
    if st.button("Recommend settings", type="primary") or "rec_done" not in st.session_state:
        st.session_state.rec_done = True
        rec = ProcessRecommender(BEST, X_TRAIN, ctrl, alpha=alpha, beta=beta)
        with st.spinner("Searching feasible settings ..."):
            r = rec.recommend(x0)
        st.session_state.rec = r
    r = st.session_state.rec
    pw0, pw1 = r.current_proba[WASTE_IDX], r.recommended_proba[WASTE_IDX]
    pt0, pt1 = r.current_proba[TARGET_IDX], r.recommended_proba[TARGET_IDX]
    st.subheader("Current process")
    st.dataframe(r.current.rename("Current value").to_frame().T, width="stretch")
    c = st.columns(2)
    c[0].metric("Current predicted class", CLASS_NAMES[int(r.current_proba.argmax())])
    c[1].metric("Current P(Waste) / P(Target)", f"{pw0:.1%} / {pt0:.1%}")
    if not r.improved:
        st.info("No feasible setting with a better score was found near the current one "
                f"({r.n_feasible}/{r.n_candidates} candidates feasible).")
    st.subheader("Model-predicted lower-risk setting")
    tbl = r.table.copy()
    st.dataframe(tbl.style.format({"Current": "{:.3f}", "Recommended": "{:.3f}", "Change": "{:+.3f}",
                                   "Change %": "{:+.1f}%"}).apply(
        lambda s: ["background-color:#e6f2f1" if (abs(v) > 1e-9) else "" for v in tbl["Change"]], axis=0,
        subset=["Recommended"]), width="stretch")
    st.subheader("Before → After (model-predicted)")
    c = st.columns(3)
    c[0].metric("Predicted Waste risk", f"{pw1:.1%}", f"{(pw1 - pw0) * 100:+.1f} pts", delta_color="inverse")
    c[1].metric("Predicted P(Target)", f"{pt1:.1%}", f"{(pt1 - pt0) * 100:+.1f} pts")
    c[2].metric("Predicted class", f"{CLASS_NAMES[int(r.current_proba.argmax())]} → {CLASS_NAMES[int(r.recommended_proba.argmax())]}")
    d = pd.DataFrame({"Class": CLASS_NAMES * 2, "Probability": np.r_[r.current_proba, r.recommended_proba],
                      "Setting": ["Current"] * 4 + ["Recommended"] * 4})
    st.plotly_chart(px.bar(d, x="Class", y="Probability", color="Setting", barmode="group", range_y=[0, 1],
                           color_discrete_sequence=["#999999", "#00798c"]), width="stretch")
    st.caption(f"{r.n_feasible} of {r.n_candidates} candidates passed the range and data-support checks. {NOTE}")
    st.subheader("Batch evaluation on test samples not predicted as Target")
    demo = pd.read_csv(RESULTS_DIR / "recommendation_demo.csv")
    s = SUMMARY["recommendation"]
    c = st.columns(4)
    c[0].metric("Samples", s["n_samples"]); c[1].metric("Improved score", f"{s['pct_improved']:.0f}%")
    c[2].metric("Mean P(Waste)", f"{s['mean_P_waste_after']:.1%}", f"{(s['mean_P_waste_after'] - s['mean_P_waste_before']) * 100:+.1f} pts", delta_color="inverse")
    c[3].metric("Mean P(Target)", f"{s['mean_P_target_after']:.1%}", f"{(s['mean_P_target_after'] - s['mean_P_target_before']) * 100:+.1f} pts")
    st.dataframe(demo, width="stretch")

elif page == "External Validation":
    st.title("External Validation - SECOM (semiconductor manufacturing)")
    if "secom" not in SUMMARY:
        st.info("SECOM experiment not run yet."); st.stop()
    s = SUMMARY["secom"]; e = s["eda"]
    st.markdown("SECOM is used **only** as an external validation dataset. It is a different domain "
                "(anonymised fab sensor data) and is never merged with the lens data. The question is "
                "whether the *methodology* stays useful, not whether lens parameters transfer.")
    c = st.columns(5)
    c[0].metric("Samples", e["n_rows"]); c[1].metric("Sensor features", e["n_features"])
    c[2].metric("Missing cells", f"{e['missing_cells_pct']:.1f}%")
    c[3].metric(">50% missing features", e["features_gt50_missing"])
    c[4].metric("Fail rate", f"{e['class_counts']['Fail'] / e['n_rows']:.1%}")
    fig("secom_01_class_and_missing.png")
    st.subheader("Model comparison (selection = CV ROC-AUC)")
    st.dataframe(pd.read_csv(RESULTS_DIR / "secom_model_comparison.csv"), width="stretch")
    st.success(s["why"])
    c = st.columns(2)
    with c[0]: fig("secom_confusion_best.png")
    with c[1]: fig("secom_roc_curves.png")
    st.subheader("Plastic Lens vs SECOM")
    st.dataframe(pd.read_csv(RESULTS_DIR / "external_validation_results.csv"), width="stretch")
    st.subheader("SHAP - SECOM sensor features (model association only)")
    c = st.columns(2)
    with c[0]: fig("secom_shap_bar_fail.png")
    with c[1]: fig("secom_shap_summary_fail.png")

else:
    st.title("About / Research Methodology")
    report = (RESULTS_DIR.parent / "REPORT.md")
    st.markdown(report.read_text() if report.exists() else "REPORT.md not found.")
