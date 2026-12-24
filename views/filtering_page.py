"""Page: Advanced Filtering"""

import streamlit as st
import pandas as pd
import numpy as np

from export_utils import make_excel

from views._common import require_data


def render(df, raw_df):
    require_data(df)

    st.subheader("Filter your dataset")

    st.write(
        "Use the available filters to select specific rows. "
        "The original and cleaned datasets will not be modified."
    )

    filtered_df = df.copy()

    # Numerical filtering
    st.markdown("### 1. Numerical filters")

    numeric_cols = filtered_df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if numeric_cols:

        selected_numeric_cols = st.multiselect(
            "Choose numerical columns to filter",
            numeric_cols,
            key="advanced_numeric_columns"
        )

        for i, column in enumerate(selected_numeric_cols):

            valid_values = pd.to_numeric(
                filtered_df[column],
                errors="coerce"
            ).replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            if valid_values.empty:
                st.warning(f"No valid numerical values in '{column}'.")
                continue

            min_value = float(valid_values.min())
            max_value = float(valid_values.max())

            if min_value == max_value:

                st.info(
                    f"Column '{column}' contains only one numerical value: {min_value}."
                )

                filtered_df = filtered_df[
                    pd.to_numeric(
                        filtered_df[column],
                        errors="coerce"
                    ) == min_value
                ]

            else:

                selected_range = st.slider(
                    f"Select range for {column}",
                    min_value=min_value,
                    max_value=max_value,
                    value=(min_value, max_value),
                    key=f"advanced_numeric_slider_{i}"
                )

                numeric_values = pd.to_numeric(
                    filtered_df[column],
                    errors="coerce"
                )

                filtered_df = filtered_df[
                    numeric_values.between(
                        selected_range[0],
                        selected_range[1]
                    )
                ]

    else:

        st.info("No numerical columns are available for filtering.")

    # Categorical filtering
    st.divider()

    st.markdown("### 2. Categorical filters")

    categorical_cols = filtered_df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()

    if categorical_cols:

        selected_categorical_cols = st.multiselect(
            "Choose categorical columns to filter",
            categorical_cols,
            key="advanced_categorical_columns"
        )

        for i, column in enumerate(selected_categorical_cols):

            unique_values = (
                filtered_df[column]
                .dropna()
                .unique()
                .tolist()
            )

            if len(unique_values) > 200:

                st.warning(
                    f"'{column}' has more than 200 unique values. "
                    "Use text search below instead."
                )

                continue

            selected_values = st.multiselect(
                f"Select values for {column}",
                options=unique_values,
                default=unique_values,
                key=f"advanced_categorical_values_{i}"
            )

            include_missing = st.checkbox(
                f"Include missing values in {column}",
                value=True,
                key=f"advanced_categorical_missing_{i}"
            )

            category_mask = filtered_df[column].isin(
                selected_values
            )

            if include_missing:
                category_mask = (
                    category_mask | filtered_df[column].isna()
                )

            filtered_df = filtered_df[category_mask]

    else:

        st.info(
            "No categorical columns are available for filtering."
        )

    # Date filtering
    st.divider()

    st.markdown("### 3. Date filter")

    date_cols = filtered_df.select_dtypes(
        include=["datetime", "datetimetz"]
    ).columns.tolist()

    if date_cols:

        date_col = st.selectbox(
            "Choose a date column",
            ["None"] + date_cols,
            key="advanced_date_column"
        )

        if date_col != "None":

            valid_dates = filtered_df[date_col].dropna()

            if not valid_dates.empty:

                min_date = valid_dates.min().date()
                max_date = valid_dates.max().date()

                date_range = st.date_input(
                    "Select date range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date,
                    key="advanced_date_range"
                )

                if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

                    start_date, end_date = date_range

                    date_values = pd.to_datetime(
                        filtered_df[date_col],
                        errors="coerce"
                    )

                    date_mask = (
                        date_values.dt.date >= start_date
                    ) & (
                        date_values.dt.date <= end_date
                    )

                    filtered_df = filtered_df[
                        date_mask | filtered_df[date_col].isna()
                    ]

            else:

                st.info(
                    f"No valid dates were found in '{date_col}'."
                )

    else:

        st.info(
            "No datetime columns detected. "
            "Convert a column to Datetime in Data Cleaning to use this filter."
        )

    # Text search
    st.divider()

    st.markdown("### 4. Text search")

    text_cols = filtered_df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    if text_cols:

        search_col = st.selectbox(
            "Choose a column to search in",
            ["None"] + text_cols,
            key="advanced_text_column"
        )

        if search_col != "None":

            search_text = st.text_input(
                "Enter text to search for",
                key="advanced_search_text"
            )

            if search_text.strip():

                text_mask = (
                    filtered_df[search_col]
                    .astype("string")
                    .str.contains(
                        search_text.strip(),
                        case=False,
                        na=False,
                        regex=False
                    )
                )

                filtered_df = filtered_df[text_mask]

    else:

        st.info(
            "No text columns are available for searching."
        )

    # Filtering results
    st.divider()

    st.subheader("Filtering results")

    original_rows = len(df)
    filtered_rows = len(filtered_df)
    removed_rows = original_rows - filtered_rows

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original rows",
        f"{original_rows:,}"
    )

    col2.metric(
        "Filtered rows",
        f"{filtered_rows:,}"
    )

    col3.metric(
        "Removed rows",
        f"{removed_rows:,}"
    )

    st.write("**Filtered dataset preview**")

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    if filtered_df.empty:

        st.warning(
            "No rows match the selected filters. "
            "Try changing or clearing some filters."
        )

    # Download filtered data
    st.divider()

    st.subheader("Download filtered dataset")

    st.download_button(
        "Download filtered dataset (CSV)",
        filtered_df.to_csv(index=False).encode("utf-8-sig"),
        "filtered_dataset.csv",
        "text/csv",
        disabled=filtered_df.empty
    )

    st.download_button(
        "Download filtered dataset (Excel)",
        make_excel(filtered_df),
        "filtered_dataset.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        disabled=filtered_df.empty
    )

    st.caption(
        "Filtering creates a separate result for preview and download. "
        "It does not change your original or cleaned dataset."
    )
