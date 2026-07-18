"""
TicketIQ — Enterprise AI Support Ticket Intelligence Platform
=============================================================================
A premium, SaaS-style Streamlit application that classifies support tickets
by category, assigns an intelligent priority, runs sentiment analysis,
extracts keywords, and surfaces business analytics for support teams.

This file owns navigation, layout shell (top bar / sidebar / footer), and
session-state bootstrapping. All ML/NLP business logic lives untouched in
utils/*.py; all screen content lives in pages_content/*.py.

Run locally:    streamlit run app.py
Deploy:         Streamlit Community Cloud, Hugging Face Spaces, Render,
                Railway, or any platform that can run a Streamlit app.
"""

import pandas as pd
import streamlit as st

from utils import theme
from utils.data_utils import generate_sample_dataset
from utils.models import train_and_compare
from utils.preprocessing import clean_text

# --------------------------------------------------------------------------
# PAGE CONFIG (must be the first Streamlit call)
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="TicketIQ | AI Support Intelligence",
    page_icon="🎫",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# SESSION STATE
# --------------------------------------------------------------------------
_DEFAULTS = {
    "dataset": None,
    "validation_report": None,
    "training_results": None,
    "vectorizer": None,
    "best_model_name": None,
    "trained_on_rows": 0,
    "batch_result_df": None,
    "history": [],
    "ui_theme": "dark",
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

theme.inject_css()

# --------------------------------------------------------------------------
# CACHED HELPERS (fast cold starts / instant repeat interactions)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _clean_series(series: pd.Series) -> pd.Series:
    return series.astype(str).apply(clean_text)


@st.cache_data(show_spinner=False)
def _load_sample_dataset(n_rows: int, seed: int = 42) -> pd.DataFrame:
    return generate_sample_dataset(n_rows=n_rows, seed=seed)


@st.cache_resource(show_spinner=False)
def _train_models_cached(texts_tuple, labels_tuple, model_names_tuple):
    return train_and_compare(list(texts_tuple), list(labels_tuple), selected_models=list(model_names_tuple))


# --------------------------------------------------------------------------
# PAGE REGISTRY
# --------------------------------------------------------------------------
from pages_content import (home, data_pages, nlp_pages, model_pages,
                            prediction_pages, dashboard_pages, insights_page,
                            history_page, settings_page)


def _upload_ticket_page():
    t1, t2 = st.tabs(["📂 Upload", "✅ Validation"])
    with t1:
        data_pages.render_upload()
    with t2:
        data_pages.render_validation()


def _ticket_analysis_page():
    t1, t2 = st.tabs(["🧹 Preprocessing", "🧮 Feature Engineering"])
    with t1:
        nlp_pages.render_preprocessing()
    with t2:
        nlp_pages.render_feature_engineering()


def _predictions_page():
    t1, t2, t3 = st.tabs(["🎯 Single Ticket", "📦 Batch", "🚦 Priority Engine"])
    with t1:
        prediction_pages.render_single_prediction()
    with t2:
        prediction_pages.render_batch_prediction()
    with t3:
        prediction_pages.render_priority_page()


def _analytics_page():
    t1, t2, t3, t4, t5 = st.tabs(["🏢 Business Dashboard", "⚡ Performance",
                                   "💬 Sentiment", "🧠 Model Training", "📊 Model Comparison"])
    with t1:
        dashboard_pages.render_business_dashboard()
    with t2:
        dashboard_pages.render_performance_metrics()
    with t3:
        prediction_pages.render_sentiment_page()
    with t4:
        model_pages.render_training()
    with t5:
        model_pages.render_comparison()


NAV = [
    ("Overview", [
        ("🏠", "Dashboard", home.render),
    ]),
    ("Data & AI Pipeline", [
        ("📂", "Upload Ticket", _upload_ticket_page),
        ("🧬", "Ticket Analysis", _ticket_analysis_page),
    ]),
    ("Intelligence", [
        ("🎯", "Predictions", _predictions_page),
        ("📈", "Analytics", _analytics_page),
        ("🔎", "Insights", insights_page.render),
    ]),
    ("Workspace", [
        ("🧾", "Reports", dashboard_pages.render_downloads),
        ("🕘", "History", history_page.render),
        ("⚙️", "Settings", settings_page.render),
        ("ℹ️", "About", dashboard_pages.render_about),
    ]),
]

_FLAT_PAGES = {label: (icon, fn) for _, group in NAV for icon, label, fn in group}

# --------------------------------------------------------------------------
# SIDEBAR — grouped, icon-based enterprise navigation
# --------------------------------------------------------------------------
with st.sidebar:
    st.html(f"""
        <div style="display:flex;align-items:center;gap:10px;margin:2px 0 4px 0;">
            <div style="width:36px;height:36px;border-radius:10px;
                 background:linear-gradient(135deg,{theme.get_palette()['primary']},{theme.get_palette()['secondary']});
                 box-shadow:0 0 14px {theme._hex_to_rgba(theme.get_palette()['primary'], 0.45)};
                 display:flex;align-items:center;justify-content:center;font-size:18px;">🎫</div>
            <div>
                <div style="font-weight:800;font-size:1.05rem;color:{theme.get_palette()['sidebar_text']};">TicketIQ</div>
                <div style="font-size:0.7rem;color:{theme.get_palette()['text_secondary']};">Enterprise AI Platform</div>
            </div>
        </div>
        """)
    st.markdown("---")

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"

    for section_name, items in NAV:
        st.html(f'<div class="tiq-nav-section">{section_name}</div>')
        for icon, label, _fn in items:
            is_active = st.session_state["active_page"] == label
            if st.button(f"{icon}  {label}", key=f"nav_btn_{label}",
                         width='stretch',
                         type="primary" if is_active else "secondary"):
                st.session_state["active_page"] = label
                st.rerun()

    st.markdown("---")
    ds = st.session_state.get("dataset")
    if ds is not None:
        theme.status_pill(f"📊 {len(ds):,} tickets loaded", kind="success")
    else:
        theme.status_pill("📭 No dataset loaded", kind="text_secondary")
    if st.session_state.get("best_model_name"):
        theme.status_pill(f"🧠 Model ready: {st.session_state['best_model_name']}", kind="accent")
    else:
        theme.status_pill("🧠 No model trained", kind="text_secondary")

    st.markdown("---")
    st.caption("v" + theme.APP_VERSION + " · Streamlit " + theme.STREAMLIT_VERSION)

# --------------------------------------------------------------------------
# MAIN CONTENT
# --------------------------------------------------------------------------
active_page_label = st.session_state.get("active_page", "Dashboard")
theme.top_bar(active_page_label)

_icon, _fn = _FLAT_PAGES.get(active_page_label, _FLAT_PAGES["Dashboard"])
_fn()

theme.footer()
