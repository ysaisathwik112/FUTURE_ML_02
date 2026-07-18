import html

import pandas as pd
import streamlit as st

from utils import theme
from utils.analytics import generate_insights


def render():
    theme.hero()

    ds = st.session_state.get("dataset")
    result_df = st.session_state.get("batch_result_df")
    results = st.session_state.get("training_results")
    best_name = st.session_state.get("best_model_name")

    source = result_df if result_df is not None else ds
    priority_col = None
    if source is not None:
        priority_col = "Predicted Priority" if "Predicted Priority" in source.columns else (
            "Priority" if "Priority" in source.columns else None)

    st.markdown("#### Overview")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        theme.kpi_card("🎫", "Total Tickets", f"{len(source):,}" if source is not None else "—",
                        color="primary", subtitle="in current dataset")
    with c2:
        high_ct = int((source[priority_col] == "High").sum()) if priority_col else None
        theme.kpi_card("🔴", "High Priority", f"{high_ct:,}" if high_ct is not None else "—",
                        color="danger", subtitle="needs urgent attention")
    with c3:
        acc = results[best_name]["accuracy"] if results and best_name else None
        theme.kpi_card("🎯", "Classification Accuracy", f"{acc*100:.1f}%" if acc is not None else "—",
                        color="success", subtitle=f"best model: {best_name}" if best_name else "not trained yet")
    with c4:
        theme.kpi_card("⚡", "Avg Response Time", "< 1s", color="accent", subtitle="single ticket prediction")

    st.write("")
    c5, c6, c7, c8 = st.columns(4)
    with c5:
        med_ct = int((source[priority_col] == "Medium").sum()) if priority_col else None
        theme.kpi_card("🟠", "Medium Priority", f"{med_ct:,}" if med_ct is not None else "—", color="warning")
    with c6:
        low_ct = int((source[priority_col] == "Low").sum()) if priority_col else None
        theme.kpi_card("🟢", "Low Priority", f"{low_ct:,}" if low_ct is not None else "—", color="success")
    with c7:
        if source is not None and "Sentiment" in source.columns:
            pos_pct = (source["Sentiment"] == "Positive").mean() * 100
            theme.kpi_card("💬", "Positive Sentiment", f"{pos_pct:.0f}%", color="success")
        else:
            theme.kpi_card("💬", "Positive Sentiment", "—", color="success", subtitle="run predictions to populate")
    with c8:
        if source is not None and "Resolution Time" in source.columns:
            avg_res = pd.to_numeric(source["Resolution Time"], errors="coerce").mean()
            theme.kpi_card("⏱️", "Avg Resolution Time", f"{avg_res:.1f}h" if pd.notna(avg_res) else "—", color="accent")
        else:
            theme.kpi_card("⏱️", "Avg Resolution Time", "—", color="accent")

    st.write("")
    st.markdown("#### Get Started")
    g1, g2, g3 = st.columns(3)
    with g1:
        st.html("""<div class="tiq-card2 tiq-fade">
            <h4>1️⃣ Upload Ticket Data</h4>
            <p class="tiq-muted">Load your ticket CSV, or use the built-in sample
            dataset to explore the platform instantly.</p>
            </div>""")
    with g2:
        st.html("""<div class="tiq-card2 tiq-fade">
            <h4>2️⃣ Train the AI Engine</h4>
            <p class="tiq-muted">Compare 7 algorithms on identical data splits —
            the best model is auto-selected by F1 score.</p>
            </div>""")
    with g3:
        st.html("""<div class="tiq-card2 tiq-fade">
            <h4>3️⃣ Predict & Act</h4>
            <p class="tiq-muted">Classify tickets, get an intelligent priority
            with an explanation, and view live analytics.</p>
            </div>""")

    if ds is None:
        st.write("")
        theme.empty_state("No dataset loaded yet — head to Upload Ticket to get started.", icon="📭")
    else:
        st.write("")
        insights = generate_insights(source if source is not None else ds)
        st.markdown("#### Executive Summary")
        st.html(f'<div class="tiq-card2 tiq-fade">{html.escape(insights["executive_summary"])}</div>')
