import streamlit as st


def require_data(df):
    """Stop the page with a warning when the working dataset has no rows."""
    if df.empty:
        st.warning("The current dataset has no rows.")
        st.stop()
