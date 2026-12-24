"""Page: Data Preprocessing"""

import streamlit as st
import numpy as np

from preprocessing import preprocess_data

from views._common import require_data


def render(df, raw_df):
    require_data(df)

    st.write(
        "Preprocessing is applied to a separate copy. "
        "Your cleaned dataset is not overwritten."
    )

    source = st.radio(
        "Start from",
        ["Cleaned dataset", "Original uploaded dataset"],
        horizontal=True
    )

    base = (
        df.copy()
        if source == "Cleaned dataset"
        else raw_df.copy()
    )

    st.subheader("Missing data handling")

    missing_choice = st.selectbox(
        "Missing-value strategy",
        [
            "Keep as is",
            "Drop rows",
            "Fill numerical with mean",
            "Fill numerical with median",
            "Fill with mode"
        ]
    )

    st.subheader("Encoding")

    categorical_cols = base.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()

    encoding_choice = st.selectbox(
        "Encoding method",
        [
            "No encoding",
            "Label Encoding",
            "One-Hot Encoding"
        ]
    )

    selected_encoding_cols = st.multiselect(
        "Categorical columns to encode",
        categorical_cols,
        default=[]
    )

    st.subheader("Scaling")

    numeric_cols = base.select_dtypes(
        include=np.number
    ).columns.tolist()

    scaling_choice = st.selectbox(
        "Scaling method",
        [
            "No scaling",
            "StandardScaler",
            "MinMaxScaler"
        ]
    )

    selected_scaling_cols = st.multiselect(
        "Numerical columns to scale",
        numeric_cols,
        default=[]
    )

    if st.button("Run preprocessing", type="primary"):

        try:

            result = preprocess_data(
                base,
                missing_choice,
                encoding_choice,
                selected_encoding_cols,
                scaling_choice,
                selected_scaling_cols
            )

            st.session_state.processed_df = result

            st.success("Preprocessing completed.")

        except Exception as exc:

            st.error(
                f"Preprocessing failed: {exc}"
            )

    if st.session_state.processed_df is not None:

        st.subheader("Processed data preview")

        st.dataframe(
            st.session_state.processed_df.head(20),
            use_container_width=True
        )
