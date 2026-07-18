import html

import streamlit as st

from utils import theme
from utils.analytics import generate_insights


def render():
    st.markdown("### 🔎 AI Insights")
    st.caption("Automatically generated, plain-English insights derived from your ticket data.")

    ds = st.session_state.get("dataset")
    result_df = st.session_state.get("batch_result_df")
    source = result_df if result_df is not None else ds

    if source is None:
        theme.empty_state("Load a dataset to generate AI insights.", icon="🔎")
        return

    category_col = "Predicted Category" if "Predicted Category" in source.columns else (
        "Category" if "Category" in source.columns else None)
    priority_col = "Predicted Priority" if "Predicted Priority" in source.columns else (
        "Priority" if "Priority" in source.columns else None)

    work = source
    if category_col and category_col != "Category":
        work = work.drop(columns=["Category"], errors="ignore").rename(columns={category_col: "Category"})
    if priority_col and priority_col != "Priority":
        work = work.drop(columns=["Priority"], errors="ignore").rename(columns={priority_col: "Priority"})
    insights = generate_insights(work)

    st.html(f'<div class="tiq-card2 tiq-fade">📋 <b>Executive Summary</b><br><br>{html.escape(insights["executive_summary"])}</div>')

    st.markdown("#### Key Insights")
    cols = st.columns(2)
    for i, h in enumerate(insights["headline"]):
        with cols[i % 2]:
            st.html(f'<div class="tiq-card2 tiq-fade">💡 {html.escape(h)}</div>')

    st.markdown("#### Recommendations")
    for r in insights["recommendations"]:
        st.html(f'<div class="tiq-card2 tiq-fade" style="border-left:4px solid var(--tiq-warning);">⚠️ {html.escape(r)}</div>')

    with st.expander("ℹ️ How these insights are generated"):
        st.write(
            "Insights are computed deterministically from pandas aggregations over "
            "the loaded ticket data (category frequency, department volume, priority "
            "mix, resolution time, peak hours) — no external model call is made, "
            "keeping this page fast and fully reproducible."
        )
