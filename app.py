from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ab_testing import (
    conversion_z_test,
    detect_outliers_iqr,
    mann_whitney_u_test,
    summarize_variants,
    validate_columns,
    welch_t_test,
)
from src.reporting import build_pdf_report

st.set_page_config(page_title="A/B Test Analyzer", page_icon="📊", layout="wide")
st.title("📊 A/B Test Analysis Tool")
st.caption("Upload an experiment CSV, detect outliers, run Z-test / t-test / Mann-Whitney U, and export a PDF summary.")

with st.sidebar:
    st.header("Configuration")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    alpha = st.slider("Significance level α", min_value=0.01, max_value=0.10, value=0.05, step=0.01)
    remove_outliers = st.checkbox("Remove IQR outliers", value=True)
    st.markdown("CSV must include a variant column with values `A` and `B`.")

@st.cache_data
def load_default_data() -> pd.DataFrame:
    return pd.read_csv("data/simulated_ab_test.csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    dataset_name = uploaded_file.name
else:
    df = load_default_data()
    dataset_name = "simulated_ab_test.csv"
    st.info("Using bundled demo dataset. Upload your own CSV from the sidebar to analyze another experiment.")

st.subheader("Dataset Preview")
st.dataframe(df.head(20), use_container_width=True)

cols = list(df.columns)
col1, col2 = st.columns(2)
with col1:
    variant_col = st.selectbox("Variant column", cols, index=cols.index("variant") if "variant" in cols else 0)
with col2:
    numeric_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    default_metric = "converted" if "converted" in numeric_cols else (numeric_cols[0] if numeric_cols else cols[0])
    metric_col = st.selectbox("Metric column", numeric_cols or cols, index=(numeric_cols or cols).index(default_metric))

try:
    validate_columns(df, variant_col, metric_col)
    working_df = df.copy()

    outlier_mask = detect_outliers_iqr(working_df, metric_col)
    st.write(f"Detected outliers by IQR rule: **{int(outlier_mask.sum())}** rows")
    if remove_outliers and outlier_mask.any():
        working_df = working_df.loc[~outlier_mask].copy()

    summary = summarize_variants(working_df, variant_col, metric_col)

    st.subheader("Variant Summary")
    st.dataframe(summary, use_container_width=True)

    st.subheader("Visualization")
    tab1, tab2 = st.tabs(["Distribution", "Mean by variant"])
    with tab1:
        fig = px.histogram(working_df, x=metric_col, color=variant_col, marginal="box", barmode="overlay", opacity=0.65)
        st.plotly_chart(fig, use_container_width=True)
    with tab2:
        fig = px.bar(summary, x=variant_col, y="mean", error_y="std", text="mean")
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Statistical Tests")
    results = []
    test_options = st.multiselect(
        "Choose tests",
        ["Two-proportion Z-test", "Welch t-test", "Mann-Whitney U-test"],
        default=["Two-proportion Z-test", "Welch t-test", "Mann-Whitney U-test"],
    )

    for test in test_options:
        try:
            if test == "Two-proportion Z-test":
                result = conversion_z_test(working_df, variant_col, metric_col, alpha)
            elif test == "Welch t-test":
                result = welch_t_test(working_df, variant_col, metric_col, alpha)
            else:
                result = mann_whitney_u_test(working_df, variant_col, metric_col, alpha)
            results.append(result)
            st.success(result.conclusion)
            st.json({
                "test": result.test_name,
                "statistic": round(result.statistic, 5),
                "p_value": round(result.p_value, 8),
                "effect_size": round(result.effect_size, 5),
                "ci_low": None if result.ci_low is None else round(result.ci_low, 5),
                "ci_high": None if result.ci_high is None else round(result.ci_high, 5),
            })
        except Exception as exc:
            st.warning(f"{test} skipped: {exc}")

    if results:
        pdf = build_pdf_report(summary, results, dataset_name)
        st.download_button(
            "Download PDF report",
            data=pdf,
            file_name="ab_test_report.pdf",
            mime="application/pdf",
        )

except Exception as exc:
    st.error(str(exc))
