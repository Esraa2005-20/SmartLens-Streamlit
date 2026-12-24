"""Page: Dashboard"""

import streamlit as st
import pandas as pd
import numpy as np

from data_loader import (
    dataset_profile
)
from data_cleaning import (
    missing_summary
)



def render(df, raw_df):
    profile = dataset_profile(df)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", f"{profile['rows']:,}")
    c2.metric("Columns", f"{profile['columns']:,}")
    c3.metric("Missing cells", f"{profile['missing_cells']:,}")
    c4.metric("Duplicate rows", f"{profile['duplicate_rows']:,}")

    st.subheader("Dataset preview")

    st.dataframe(
        df.head(10),
        use_container_width=True
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Column data types")

        st.dataframe(
            pd.DataFrame({
                "Column": df.columns.astype(str),
                "Data type": df.dtypes.astype(str).values
            }),
            use_container_width=True
        )

    with right:

        st.subheader("Missing values")

        miss = missing_summary(df)

        st.dataframe(
            miss[miss["Missing Count"] > 0],
            use_container_width=True
        )

    st.subheader("Numerical summary")

    if len(df.select_dtypes(include=np.number).columns):

        st.dataframe(
            df.describe().T,
            use_container_width=True
        )

    else:
        st.info("No numerical columns were detected.")
