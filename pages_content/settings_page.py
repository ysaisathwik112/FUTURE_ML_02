import streamlit as st

from utils import theme


def render():
    st.markdown("### ⚙️ Settings")

    st.markdown("#### Appearance")
    c1, c2 = st.columns([1, 3])
    with c1:
        current = st.session_state.get("ui_theme", "light")
        choice = st.radio("Theme", ["light", "dark"], index=0 if current == "light" else 1,
                           format_func=lambda x: "☀️ Light" if x == "light" else "🌙 Dark")
        if choice != current:
            st.session_state["ui_theme"] = choice
            st.rerun()
    with c2:
        st.html(
            '<div class="tiq-card2">The color theme applies the enterprise palette in '
            'either light or dark mode across the whole app. Streamlit\'s own light/dark '
            'setting (top-right menu → Settings) also works alongside this.</div>')

    st.markdown("#### Cache & Performance")
    cc1, cc2, cc3 = st.columns(3)
    with cc1:
        if st.button("🧹 Clear data cache"):
            st.cache_data.clear()
            st.success("Data cache cleared.")
    with cc2:
        if st.button("🧹 Clear model cache"):
            st.cache_resource.clear()
            st.success("Model cache cleared.")
    with cc3:
        if st.button("🔄 Reset session"):
            keys = list(st.session_state.keys())
            for k in keys:
                if k != "ui_theme":
                    del st.session_state[k]
            st.success("Session reset. Reload the Dashboard to start fresh.")

    st.markdown("#### Model Defaults")
    st.session_state.setdefault("default_test_size", 0.2)
    st.session_state["default_test_size"] = st.slider(
        "Default test set size for Model Training", 0.1, 0.4,
        st.session_state["default_test_size"], 0.05)

    st.markdown("#### About This Environment")
    st.html(f"""<div class="tiq-card2">
        <b>App version:</b> {theme.APP_VERSION}<br>
        <b>Python:</b> {theme.PYTHON_VERSION}<br>
        <b>Streamlit:</b> {theme.STREAMLIT_VERSION}
        </div>""")
