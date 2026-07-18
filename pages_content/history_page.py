import pandas as pd
import streamlit as st

from utils import theme


def render():
    st.markdown("### 🕘 Prediction History")
    st.caption("A running log of predictions made during this session (cleared on refresh).")

    history = st.session_state.get("history", [])

    if not history:
        theme.empty_state("No predictions yet. Try Single Ticket or Batch Prediction "
                           "under Predictions — every run is logged here.", icon="🕘")
        return

    hist_df = pd.DataFrame(history)
    st.dataframe(hist_df.sort_values("Timestamp", ascending=False), width='stretch', hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Total Predictions Logged", len(hist_df))
    with c2:
        st.metric("Batch Runs", int((hist_df["Type"] == "Batch").sum()))

    st.download_button("⬇️ Download history as CSV", hist_df.to_csv(index=False).encode("utf-8"),
                        "prediction_history.csv", "text/csv")

    if st.button("🗑️ Clear History"):
        st.session_state["history"] = []
        st.rerun()


def log_prediction(entry: dict):
    """Append a prediction record to the session history log."""
    import datetime as dt
    entry = {"Timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), **entry}
    st.session_state.setdefault("history", [])
    st.session_state["history"].insert(0, entry)
    st.session_state["history"] = st.session_state["history"][:200]
