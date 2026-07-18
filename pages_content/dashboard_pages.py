import io
import zipfile

import pandas as pd
import streamlit as st

from utils.analytics import generate_insights
from utils import theme, viz


def render_business_dashboard():
    st.title("🏢 Business Analytics Dashboard")
    df = st.session_state.get("batch_result_df")
    base_df = st.session_state.get("dataset")

    source = df if df is not None else base_df
    if source is None:
        theme.empty_state("No data available yet. Upload a dataset to see business analytics.", icon="🏢")
        return

    priority_col = "Predicted Priority" if "Predicted Priority" in source.columns else (
        "Priority" if "Priority" in source.columns else None)
    category_col = "Predicted Category" if "Predicted Category" in source.columns else (
        "Category" if "Category" in source.columns else None)

    insights_source = source
    if category_col and category_col != "Category":
        insights_source = insights_source.drop(columns=["Category"], errors="ignore").rename(columns={category_col: "Category"})
    if priority_col and priority_col != "Priority":
        insights_source = insights_source.drop(columns=["Priority"], errors="ignore").rename(columns={priority_col: "Priority"})
    insights = generate_insights(insights_source)

    st.markdown("### Executive Summary")
    st.success(insights["executive_summary"])

    st.markdown("### Key Insights")
    for h in insights["headline"]:
        st.write(f"• {h}")

    st.markdown("### Recommendations")
    for r in insights["recommendations"]:
        st.warning(f"💡 {r}")

    st.markdown("### Visual Overview")
    c1, c2 = st.columns(2)
    with c1:
        if category_col:
            fig = viz.bar_distribution(source[category_col], "Category-wise Tickets", "Category")
            st.pyplot(fig, width='stretch')
    with c2:
        if priority_col:
            fig2 = viz.bar_distribution(source[priority_col], "Priority Distribution", "Priority",
                                         color_map=viz.PRIORITY_COLORS)
            st.pyplot(fig2, width='stretch')

    c1b, c2b = st.columns(2)
    with c1b:
        if category_col:
            st.altair_chart(viz.altair_distribution_chart(source[category_col], "Category Distribution (Interactive)"),
                             width='stretch')
    with c2b:
        if "Created Date" in source.columns:
            try:
                st.altair_chart(viz.altair_trend_chart(source, "Created Date", "Daily Ticket Volume Trend"),
                                 width='stretch')
            except Exception:
                pass

    c3, c4 = st.columns(2)
    with c3:
        if "Department" in source.columns:
            fig3 = viz.bar_distribution(source["Department"], "Department-wise Tickets", "Department", horizontal=True)
            st.pyplot(fig3, width='stretch')
    with c4:
        if "Department" in source.columns and priority_col:
            fig4 = viz.heatmap_crosstab(source, "Department", priority_col, "Department vs Priority Heatmap")
            st.pyplot(fig4, width='stretch')

    if "Resolution Time" in source.columns:
        fig5 = viz.histogram_plot(pd.to_numeric(source["Resolution Time"], errors="coerce"),
                                   "Resolution Time Distribution", "Hours")
        st.pyplot(fig5, width='stretch')

    if "Ticket Description" in source.columns:
        st.markdown("### Word Cloud")
        from utils.nlp_features import top_corpus_keywords
        with st.spinner("Building word cloud..."):
            top_kw = top_corpus_keywords(source["Ticket Description"].astype(str).tolist(), top_n=60)
        if top_kw:
            fig_wc = viz.wordcloud_figure(top_kw, "Most Frequent Ticket Terms")
            st.pyplot(fig_wc, width='stretch')
            st.download_button("⬇️ Download word cloud", viz.fig_to_png_bytes(fig_wc), "wordcloud.png", "image/png")


def render_performance_metrics():
    st.title("⚡ Performance Metrics")
    results = st.session_state.get("training_results")

    st.markdown("### Response Time Targets")
    c1, c2, c3 = st.columns(3)
    c1.metric("Single Prediction Target", "< 1 second")
    c2.metric("Batch (100 Tickets) Target", "< 3 seconds")
    c3.metric("Overall Interaction Target", "< 3 seconds")

    if not results:
        st.info("Train models on the **Model Training** page to see live performance metrics.")
        return

    st.markdown("### Model Timing Comparison")
    rows = [{"Model": name, "Train Time (s)": r["train_time"], "Predict Time (s)": r["predict_time"],
             "Vectorize Time (s)": r["vectorize_time"]} for name, r in results.items()]
    timing_df = pd.DataFrame(rows).sort_values("Predict Time (s)")
    st.dataframe(timing_df.style.format(precision=4), width='stretch')

    fastest = timing_df.iloc[0]
    st.success(f"⚡ Fastest inference: **{fastest['Model']}** ({fastest['Predict Time (s)']*1000:.1f} ms on test set)")


def render_downloads():
    st.title("⬇️ Reports & Downloads")
    df = st.session_state.get("dataset")
    result_df = st.session_state.get("batch_result_df")
    results = st.session_state.get("training_results")

    if df is not None:
        st.download_button("📄 Download dataset (CSV)", df.to_csv(index=False).encode("utf-8"),
                            "dataset.csv", "text/csv")
    if result_df is not None:
        st.download_button("📄 Download batch prediction results (CSV)",
                            result_df.to_csv(index=False).encode("utf-8"),
                            "batch_predictions.csv", "text/csv")

    if results:
        st.markdown("### Model Comparison Report")
        rows = [{"Model": n, "Accuracy": r["accuracy"], "Precision": r["precision"],
                 "Recall": r["recall"], "F1": r["f1"]} for n, r in results.items()]
        report_df = pd.DataFrame(rows)
        st.download_button("📄 Download model comparison report (CSV)",
                            report_df.to_csv(index=False).encode("utf-8"),
                            "model_comparison_report.csv", "text/csv")

    source = result_df if result_df is not None else df
    if source is not None:
        st.markdown("### Executive Report")
        st.caption("A plain-text summary combining dataset stats, model performance, and business insights.")
        if st.button("📝 Generate Executive Report", type="primary"):
            work = source
            if "Predicted Category" in work.columns:
                work = work.drop(columns=["Category"], errors="ignore").rename(columns={"Predicted Category": "Category"})
            if "Predicted Priority" in work.columns:
                work = work.drop(columns=["Priority"], errors="ignore").rename(columns={"Predicted Priority": "Priority"})
            insights = generate_insights(work)
            lines = [
                "=" * 60, "TicketIQ — EXECUTIVE REPORT", "=" * 60, "",
                f"Tickets analyzed: {len(source)}", "",
                "KEY INSIGHTS", "-" * 60,
            ]
            lines += [f"- {h}" for h in insights["headline"]]
            lines += ["", "RECOMMENDATIONS", "-" * 60]
            lines += [f"- {r}" for r in insights["recommendations"]]
            if results and st.session_state.get("best_model_name"):
                best = st.session_state["best_model_name"]
                r = results[best]
                lines += ["", "MODEL PERFORMANCE", "-" * 60,
                          f"Best model: {best}",
                          f"Accuracy: {r['accuracy']:.3f}  |  F1: {r['f1']:.3f}  |  "
                          f"Precision: {r['precision']:.3f}  |  Recall: {r['recall']:.3f}"]
            lines += ["", "=" * 60, "Generated by TicketIQ Enterprise", "=" * 60]
            report_text = "\n".join(lines)
            st.text_area("Preview", report_text, height=320)
            st.download_button("⬇️ Download report (TXT)", report_text.encode("utf-8"),
                                "ticketiq_executive_report.txt", "text/plain")

    if df is None and result_df is None and not results:
        theme.empty_state("Nothing to download yet — load a dataset and/or run predictions first.", icon="⬇️")


def render_about():
    st.title("ℹ️ About TicketIQ")
    st.markdown(f"""
**TicketIQ** is an enterprise-grade AI Support Ticket Intelligence Platform, built to demonstrate an end-to-end applied ML workflow:

- **Data validation** — automatic quality checks on uploaded ticket data
- **NLP preprocessing** — a transparent, explainable cleaning pipeline
- **Multi-model training** — 7 candidate algorithms compared on identical splits
- **Category classification** — 15 real-world support ticket categories
- **Priority engine** — hybrid ML + business-rule priority scoring with explanations
- **Sentiment analysis** — lexicon-based polarity detection
- **Business analytics** — automatically generated executive insights

**Tech stack:** Python {theme.PYTHON_VERSION}, Streamlit {theme.STREAMLIT_VERSION}, scikit-learn,
NumPy, Pandas, Matplotlib, Seaborn, Altair, WordCloud.

**Performance:** cached model/vectorizer loading, vectorized batch inference,
and a lightweight rule-based sentiment/priority layer keep response times
under the 1s (single) / 3s (batch of 100) targets.

**Version:** {theme.APP_VERSION}

---
Built as a portfolio-grade demonstration project. Not affiliated with any
production support platform.
    """)
