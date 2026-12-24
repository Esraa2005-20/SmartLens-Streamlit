"""Page: Data Explorer"""

import streamlit as st
import pandas as pd
import numpy as np

from data_loader import (
    dataset_profile
)



def render(df, raw_df):
    st.subheader("Dataset information")

    profile = dataset_profile(df)

    a, b, c = st.columns(3)

    a.metric("Rows", profile["rows"])
    b.metric("Columns", profile["columns"])
    c.metric("Memory usage", f"{profile['memory_mb']:.2f} MB")

    max_rows = int(max(1, min(100, len(df))))
    default_rows = min(10, max_rows)

    st.write("**First rows**")

    n_first = st.slider(
        "Number of first rows to show",
        min_value=1,
        max_value=max_rows,
        value=default_rows,
        key="explorer_first_n"
    ) if max_rows > 1 else 1

    st.dataframe(
        df.head(n_first),
        use_container_width=True
    )

    st.write("**Last rows**")

    n_last = st.slider(
        "Number of last rows to show",
        min_value=1,
        max_value=max_rows,
        value=default_rows,
        key="explorer_last_n"
    ) if max_rows > 1 else 1

    st.dataframe(
        df.tail(n_last),
        use_container_width=True
    )

    st.write("**Column names and data types**")

    st.dataframe(
        pd.DataFrame({
            "Column": df.columns.astype(str),
            "Data type": df.dtypes.astype(str).values
        }),
        use_container_width=True
    )

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()

    x, y = st.columns(2)

    x.write("**Numerical columns**")
    x.write(numeric_cols if numeric_cols else "None detected")

    y.write("**Categorical columns**")
    y.write(categorical_cols if categorical_cols else "None detected")

    st.write("**Descriptive statistics**")

    st.dataframe(
        df.describe(include="all").T,
        use_container_width=True
    )
