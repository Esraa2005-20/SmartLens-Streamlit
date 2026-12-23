"""Page: Data Quality"""

import streamlit as st

from data_quality import (
    generate_quality_report,
    calculate_quality_score
)

from views._common import require_data


def render(df, raw_df):
    require_data(df)

    st.subheader("Overall Data Quality")

    try:
        quality_score = calculate_quality_score(df)

        st.metric(
            "Data Quality Score",
            f"{quality_score:.2f} / 100"
        )

        if quality_score >= 90:
            st.success("Excellent data quality.")
        elif quality_score >= 70:
            st.info("Good data quality, but some improvements are needed.")
        elif quality_score >= 50:
            st.warning("Moderate data quality. Cleaning is recommended.")
        else:
            st.error("Low data quality. Significant cleaning is recommended.")

        st.divider()

        st.subheader("Dataset Quality Summary")

        total_rows = len(df)
        total_columns = len(df.columns)
        total_missing = int(df.isna().sum().sum())
        duplicate_rows = int(df.duplicated().sum())
        total_cells = total_rows * total_columns

        missing_percentage = (
            total_missing / total_cells * 100
            if total_cells > 0 else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Rows", f"{total_rows:,}")
        col2.metric("Total Columns", f"{total_columns:,}")
        col3.metric("Missing Values", f"{total_missing:,}")
        col4.metric("Duplicate Rows", f"{duplicate_rows:,}")

        st.metric(
            "Missing Values Percentage",
            f"{missing_percentage:.2f}%"
        )

        st.divider()

        st.subheader("Detailed Column Quality Report")

        quality_report = generate_quality_report(df)

        st.dataframe(
            quality_report,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            label="Download Data Quality Report (CSV)",
            data=quality_report.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="data_quality_report.csv",
            mime="text/csv"
        )

        st.divider()

        st.subheader("Understanding the Quality Report")

        st.write("""
        - **Missing Values:** Number of empty cells in each column.
        - **Missing %:** Percentage of missing values in each column.
        - **Unique Values:** Number of distinct non-missing values.
        - **Duplicates:** Number of duplicated rows.
        - **Outliers:** Numerical values outside the IQR limits.
        - **Constant Column:** Indicates columns with one or zero unique values.
        """)

        st.caption(
            "The quality score is indicative and is based on missing values "
            "and duplicate rows. Other quality indicators are displayed "
            "in the detailed report."
        )

    except Exception as exc:
        st.error(f"Could not generate the data quality report: {exc}")
