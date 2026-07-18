import pandas as pd
import streamlit as st

from utils.data_utils import generate_sample_dataset, validate_dataset
from utils import theme, viz


def render_upload():
    st.title("📂 Dataset Upload")
    st.write("Upload a support ticket CSV, or load the built-in synthetic "
             "sample dataset to explore the platform immediately.")

    c1, c2 = st.columns([2, 1])
    with c1:
        uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    with c2:
        st.write("")
        st.write("")
        n_rows = st.number_input("Sample size", min_value=100, max_value=3000,
                                  value=600, step=100)
        if st.button("🧪 Use sample dataset", width='stretch'):
            with st.spinner("Generating synthetic dataset..."):
                df = generate_sample_dataset(n_rows=int(n_rows))
            st.session_state["dataset"] = df
            st.session_state["validation_report"] = validate_dataset(df)
            st.success(f"Loaded sample dataset with {len(df)} tickets.")

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.session_state["dataset"] = df
            st.session_state["validation_report"] = validate_dataset(df)
            st.success(f"Uploaded '{uploaded.name}' — {len(df)} rows, {df.shape[1]} columns.")
        except Exception as e:
            st.error(f"Could not read CSV: {e}")

    df = st.session_state.get("dataset")
    if df is not None:
        st.markdown("### Preview")
        st.dataframe(df.head(20), width='stretch')
        st.download_button("⬇️ Download current dataset as CSV",
                            df.to_csv(index=False).encode("utf-8"),
                            file_name="tickets_dataset.csv", mime="text/csv")
    else:
        st.warning("No dataset loaded yet. Upload a CSV or use the sample dataset above.")


def render_validation():
    st.title("✅ Data Validation")
    df = st.session_state.get("dataset")
    report = st.session_state.get("validation_report")

    if df is None or report is None:
        theme.empty_state("No dataset loaded yet. Upload a CSV or use the sample dataset on the Upload Ticket page.", icon="✅")
        return

    if report["is_valid"]:
        st.success("Dataset passed validation — 'Ticket Description' column found.")
    else:
        st.error(f"Missing required column(s): {report['missing_required']}")

    if report["missing_recommended"]:
        with st.expander("⚠️ Missing recommended columns (optional but improves insights)"):
            st.write(", ".join(report["missing_recommended"]))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{report['n_rows']:,}")
    c2.metric("Columns", report["n_cols"])
    c3.metric("Duplicate Rows", report["duplicate_rows"])
    c4.metric("Invalid Records", report["invalid_records"])

    tab1, tab2, tab3, tab4 = st.tabs(["Missing Values", "Data Types", "Class Distribution", "Ticket Length"])

    with tab1:
        nulls = pd.Series(report["null_counts"]).sort_values(ascending=False)
        nulls = nulls[nulls > 0]
        if len(nulls):
            st.dataframe(nulls.rename("Missing Count"), width='stretch')
        else:
            st.success("No missing values detected.")

    with tab2:
        st.dataframe(pd.Series(report["dtypes"]).rename("dtype"), width='stretch')

    with tab3:
        cc1, cc2 = st.columns(2)
        with cc1:
            if "category_distribution" in report:
                st.write("**Category Distribution**")
                fig = viz.bar_distribution(df["Category"], "Category Distribution", "Category")
                st.pyplot(fig, width='stretch')
        with cc2:
            if "priority_distribution" in report:
                st.write("**Priority Distribution**")
                fig = viz.bar_distribution(df["Priority"], "Priority Distribution", "Priority",
                                            color_map=viz.PRIORITY_COLORS)
                st.pyplot(fig, width='stretch')

    with tab4:
        if "ticket_length_stats" in report:
            stats = report["ticket_length_stats"]
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Mean Length", f"{stats['mean']:.0f}")
            s2.metric("Median Length", f"{stats['median']:.0f}")
            s3.metric("Min Length", stats["min"])
            s4.metric("Max Length", stats["max"])
            fig = viz.histogram_plot(df["Ticket Description"].astype(str).str.len(),
                                      "Ticket Length Distribution", "Character Count")
            st.pyplot(fig, width='stretch')
