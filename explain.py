"""SHAP explanations for the dashboard."""
import joblib
import pandas as pd
import shap
import streamlit as st

from pipeline import TARGETS, features, load


@st.cache_data(ttl=3600)
def contributions(target, h):
    model = joblib.load("models.joblib")[target]
    if model is None:
        return None
    row = features(load(live=True), target, h).iloc[[-1]]
    values = shap.TreeExplainer(model).shap_values(row)[0]
    result = pd.DataFrame({"feature": row.columns, "impact": values})
    order = result["impact"].abs().sort_values(ascending=False).index
    return result.loc[order].head(8)


def show():
    st.subheader("🔍 Why this forecast?")
    target = st.selectbox("Metric", TARGETS)
    h = st.slider("Hours ahead", 1, 24, 6)
    result = contributions(target, h)
    if result is None:
        st.info("This metric uses the naive baseline (same hour yesterday), so there is no model to explain.")
        return
    st.bar_chart(result, x="feature", y="impact", horizontal=True)
    st.caption("Positive values push the forecast up, negative values push it down. "
               "naive = same hour yesterday, lag = earlier values, h = hours ahead. "
               "wind_u and wind_v are the two components of the wind.")