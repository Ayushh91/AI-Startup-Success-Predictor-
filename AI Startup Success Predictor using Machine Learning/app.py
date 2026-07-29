"""Streamlit app for the AI Startup Success Predictor."""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.model_pipeline import (
    dataset_options, feature_importance, load_metrics,
    predict_startup, train_and_save_model,
)

st.set_page_config(page_title="Startup Success Predictor", page_icon="🚀", layout="wide")
styles_path = Path(__file__).with_name("styles.css")
if styles_path.exists():
    st.markdown(f"<style>{styles_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

st.title("🚀 AI Startup Success Predictor")
st.write("Predict startup success using a machine-learning model trained on historical startup data.")

with st.sidebar:
    st.header("Project controls")
    st.success("Using the cleaned real Startup Success Prediction dataset.")
    if st.button("Retrain all 4 models", use_container_width=True):
        with st.spinner("Training Logistic Regression, Decision Tree, Random Forest and XGBoost..."):
            train_and_save_model()
        st.success("Models retrained successfully.")
        st.rerun()

metrics = load_metrics()
options = dataset_options()

st.subheader("Model snapshot")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Best model", metrics["best_model"])
c2.metric("Dataset records", f"{metrics['dataset_rows']:,}")
c3.metric("Training records", f"{metrics['train_rows']:,}")
c4.metric("Successful startups", f"{metrics['target_rate']:.1%}")

with st.form("prediction_form"):
    st.subheader("Startup profile")
    st.caption("Enter historical startup characteristics. Funding amounts are entered in USD.")

    a, b, c = st.columns(3)
    funding = a.number_input("Total funding (USD)", min_value=0.0, value=5_000_000.0, step=100_000.0)
    rounds = b.number_input("Funding rounds", min_value=0, value=2, step=1)
    relationships = c.number_input("Business relationships", min_value=0, value=5, step=1)

    first_age = a.number_input("Age at first funding (years)", min_value=0.0, value=1.0, step=0.25)
    last_age = b.number_input("Age at last funding (years)", min_value=0.0, value=3.0, step=0.25)
    milestones = c.number_input("Milestones", min_value=0, value=2, step=1)

    participants = a.number_input("Average funding-round participants", min_value=0.0, value=2.0, step=0.1)
    category = b.selectbox("Industry / category", options["categories"])
    state = c.selectbox("State code", options["states"])

    st.markdown("##### Funding and investor signals")
    d, e, f = st.columns(3)
    has_vc = d.checkbox("Has VC funding")
    has_angel = e.checkbox("Has angel funding")
    top500 = f.checkbox("Top-500 indicator")

    r1, r2, r3, r4 = st.columns(4)
    round_a = r1.checkbox("Round A")
    round_b = r2.checkbox("Round B")
    round_c = r3.checkbox("Round C")
    round_d = r4.checkbox("Round D")

    submitted = st.form_submit_button("Predict startup success", type="primary")

if submitted:
    duration = max(0.0, last_age - first_age)
    funding_per_round = funding / rounds if rounds > 0 else funding
    values = {
        "funding_total_usd": funding,
        "funding_rounds": rounds,
        "age_first_funding_year": first_age,
        "age_last_funding_year": last_age,
        "relationships": relationships,
        "milestones": milestones,
        "avg_participants": participants,
        "category_code": category,
        "state_code": state,
        "has_VC": int(has_vc),
        "has_angel": int(has_angel),
        "has_roundA": int(round_a),
        "has_roundB": int(round_b),
        "has_roundC": int(round_c),
        "has_roundD": int(round_d),
        "is_top500": int(top500),
        "funding_per_round": funding_per_round,
        "funding_duration_years": duration,
    }
    label, probability = predict_startup(values)
    st.subheader("Prediction result")
    if label:
        st.success(f"Successful startup prediction — probability: **{probability:.1%}**")
    else:
        st.warning(f"Not-successful startup prediction — success probability: **{probability:.1%}**")
    st.progress(int(round(probability * 100)))

st.divider()
tab1, tab2 = st.tabs(["Model comparison", "Feature importance"])

with tab1:
    st.subheader("80/20 test-set performance")
    rows = []
    for model, vals in metrics["metrics"].items():
        row = {"Model": model}
        row.update({k: v for k, v in vals.items() if k != "confusion_matrix"})
        rows.append(row)
    score_table = pd.DataFrame(rows)
    st.dataframe(score_table, use_container_width=True, hide_index=True)
    st.caption("Models are compared using Accuracy, Precision, Recall, F1 Score and ROC-AUC.")

    selected = st.selectbox("Show confusion matrix for", list(metrics["metrics"].keys()))
    cm = metrics["metrics"][selected]["confusion_matrix"]
    st.dataframe(
        pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"]),
        use_container_width=True,
    )

with tab2:
    st.subheader("Feature importance")
    importance = feature_importance()
    if importance.empty:
        st.info("Retrain the models to calculate feature importance.")
    else:
        st.bar_chart(importance.set_index("feature"))
        st.caption("Permutation importance shows association with predictive performance, not causation.")

st.caption("Educational ML project. Predictions are based on historical data and are not investment advice.")
