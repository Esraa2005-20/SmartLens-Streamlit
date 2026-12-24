"""Page: Exploratory Data Analysis"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from eda import (
    build_eda_summary, frequency_table, group_analysis,
    correlation_matrix, relationship_analysis, looks_multi_value
)

from views._common import require_data


def render(df, raw_df):
    require_data(df)

    st.subheader("Descriptive statistical analysis")

    st.caption(
        "Statistics are generated dynamically for all columns. "
        "Numerical columns include mean, median, mode, standard deviation, "
        "minimum and maximum; categorical columns include count, unique "
        "values, mode and most frequent value."
    )

    st.dataframe(
        build_eda_summary(df),
        use_container_width=True
    )

    cat_cols = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()

    num_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if cat_cols:

        st.subheader("Frequency distribution")

        freq_col = st.selectbox(
            "Choose a categorical column",
            cat_cols,
            key="eda_frequency_column"
        )

        split_values = st.checkbox(
            "Several answers are stored in one cell (separated by ;). Count each answer separately.",
            value=looks_multi_value(df[freq_col]),
            key=f"eda_frequency_split_{freq_col}",
            help="Example: 'Python;Java;SQL' is counted as Python, Java and SQL. "
                 "Percentages are then the share of respondents who answered."
        )

        st.dataframe(
            frequency_table(df, freq_col, ";" if split_values else None),
            use_container_width=True
        )

    else:

        st.info(
            "No categorical columns are available for frequency distributions."
        )

    st.subheader("Group-by and aggregation")

    if df.columns.size >= 2:

        group_col = st.selectbox(
            "Group by column",
            df.columns.tolist(),
            key="eda_group_column"
        )

        available_agg_cols = [
            col for col in df.columns if col != group_col
        ]

        value_col = st.selectbox(
            "Column to aggregate",
            available_agg_cols,
            key="eda_value_column"
        )

        agg_options = ["count"]

        if (
            pd.api.types.is_numeric_dtype(df[value_col])
            and not pd.api.types.is_bool_dtype(df[value_col])
        ):

            agg_options = [
                "mean", "sum", "count", "min",
                "max", "median", "std"
            ]

        agg = st.selectbox(
            "Aggregation",
            agg_options,
            key="eda_aggregation"
        )

        try:

            st.dataframe(
                group_analysis(df, group_col, value_col, agg),
                use_container_width=True
            )

        except Exception as exc:

            st.warning(
                f"Could not calculate this aggregation: {exc}"
            )

    else:

        st.info(
            "Group-by analysis requires at least two columns."
        )

    st.subheader("Correlation analysis")

    if len(num_cols) >= 2:

        selected_corr_cols = st.multiselect(
            "Select numerical columns for correlation",
            num_cols,
            default=num_cols,
            key="eda_correlation_columns"
        )

        if len(selected_corr_cols) >= 2:

            corr_result = correlation_matrix(
                df,
                selected_corr_cols
            )

            st.dataframe(
                corr_result,
                use_container_width=True
            )

            if not corr_result.empty:

                corr_fig = px.imshow(
                    corr_result,
                    text_auto=".2f",
                    aspect="auto",
                    color_continuous_scale="RdBu_r",
                    zmin=-1,
                    zmax=1,
                    title="Correlation Heatmap"
                )

                st.plotly_chart(
                    corr_fig,
                    use_container_width=True
                )

        else:

            st.info(
                "Select at least two numerical columns to calculate correlation."
            )

    else:

        st.info(
            "Correlation analysis requires at least two numerical columns."
        )

    st.divider()

    st.subheader("Relationship Analysis")

    st.caption(
        "Select any two columns to visualize and understand the relationship "
        "between them. The chart type is selected automatically based on "
        "their data types."
    )

    if len(df.columns) >= 2:

        first_col = st.selectbox(
            "First column",
            df.columns.tolist(),
            key="eda_relationship_first"
        )

        second_options = [
            col for col in df.columns if col != first_col
        ]

        second_col = st.selectbox(
            "Second column",
            second_options,
            key="eda_relationship_second"
        )

        if st.button(
            "Analyze Relationship",
            type="primary",
            key="eda_analyze_relationship"
        ):

            try:

                result = relationship_analysis(
                    df,
                    first_col,
                    second_col
                )

                st.divider()

                st.subheader("Relationship Visualization")

                if result["type"] == "numeric_numeric":

                    valid = df[
                        [first_col, second_col]
                    ].replace(
                        [np.inf, -np.inf], np.nan
                    ).dropna()

                    corr = result["correlation"]

                    if not valid.empty:

                        fig = px.scatter(
                            valid,
                            x=first_col,
                            y=second_col,
                            title=f"{first_col} vs {second_col}",
                            opacity=0.65,
                            labels={
                                first_col: first_col,
                                second_col: second_col
                            }
                        )

                        if valid[first_col].nunique() > 1:
                            x = valid[first_col].astype(float)
                            y = valid[second_col].astype(float)
                            slope, intercept = np.polyfit(x, y, 1)
                            ends = np.array([x.min(), x.max()])
                            fig.add_scatter(
                                x=ends,
                                y=slope * ends + intercept,
                                mode="lines",
                                name="Trend line"
                            )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    st.metric(
                        "Pearson Correlation",
                        (
                            "Not available"
                            if pd.isna(corr)
                            else f"{corr:.3f}"
                        )
                    )

                    if pd.isna(corr):

                        conclusion = (
                            "A reliable correlation could not be calculated. "
                            "There may be insufficient valid values or no "
                            "variation in one of the selected columns."
                        )

                    elif corr >= 0.7:

                        conclusion = (
                            "There is a strong positive linear relationship. "
                            "Higher values in one column tend to be associated "
                            "with higher values in the other."
                        )

                    elif corr >= 0.3:

                        conclusion = (
                            "There is a moderate positive linear relationship. "
                            "The two columns tend to increase together."
                        )

                    elif corr > -0.3:

                        conclusion = (
                            "There is a weak linear relationship between "
                            "the selected columns."
                        )

                    elif corr > -0.7:

                        conclusion = (
                            "There is a moderate negative linear relationship. "
                            "Higher values in one column tend to be associated "
                            "with lower values in the other."
                        )

                    else:

                        conclusion = (
                            "There is a strong negative linear relationship. "
                            "As one column increases, the other tends to decrease."
                        )

                    st.info(
                        f"**Conclusion:** {conclusion}"
                    )

                    st.caption(
                        f"Analysis used {len(valid):,} valid rows. "
                        "Correlation does not prove causation."
                    )

                elif result["type"] == "numeric_categorical":

                    numeric_col = result["numeric_column"]
                    category_col = result["category_column"]

                    plot_df = df[
                        [category_col, numeric_col]
                    ].replace(
                        [np.inf, -np.inf], np.nan
                    ).dropna().copy()

                    top_categories = (
                        plot_df[category_col]
                        .value_counts()
                        .head(20)
                        .index
                    )

                    plot_df = plot_df[
                        plot_df[category_col].isin(top_categories)
                    ]

                    if not plot_df.empty:

                        fig = px.box(
                            plot_df,
                            x=category_col,
                            y=numeric_col,
                            title=(
                                f"{numeric_col} across "
                                f"{category_col} groups"
                            )
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "There are no valid rows to visualize."
                        )

                    st.write("**Group statistics**")

                    st.dataframe(
                        result["table"],
                        use_container_width=True
                    )

                    grouped = result["table"].dropna(
                        subset=["mean"]
                    )

                    if len(grouped) >= 2:

                        highest = grouped.loc[
                            grouped["mean"].idxmax()
                        ]

                        lowest = grouped.loc[
                            grouped["mean"].idxmin()
                        ]

                        conclusion = (
                            f"'{highest[category_col]}' has the highest "
                            f"average {numeric_col} "
                            f"({highest['mean']:.2f}), while "
                            f"'{lowest[category_col]}' has the lowest "
                            f"average ({lowest['mean']:.2f})."
                        )

                    else:

                        conclusion = (
                            "There are not enough groups with valid "
                            "numerical values to compare their averages."
                        )

                    st.info(
                        f"**Conclusion:** {conclusion}"
                    )

                    st.caption(
                        "The chart displays up to 20 of the most frequent "
                        "categories to keep it readable."
                    )

                else:

                    cross_tab = result["table"].copy()

                    cross_tab = cross_tab.drop(
                        index="All",
                        columns="All",
                        errors="ignore"
                    )

                    row_categories = (
                        df[first_col]
                        .fillna("Missing")
                        .astype(str)
                        .value_counts()
                        .head(15)
                        .index
                    )

                    col_categories = (
                        df[second_col]
                        .fillna("Missing")
                        .astype(str)
                        .value_counts()
                        .head(15)
                        .index
                    )

                    cross_tab = cross_tab.reindex(
                        index=row_categories,
                        columns=col_categories,
                        fill_value=0
                    )

                    if not cross_tab.empty:

                        fig = px.imshow(
                            cross_tab,
                            text_auto=True,
                            aspect="auto",
                            color_continuous_scale="Blues",
                            title=f"{first_col} vs {second_col}",
                            labels={
                                "x": second_col,
                                "y": first_col,
                                "color": "Count"
                            }
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                    st.write("**Cross-tabulation table**")

                    st.dataframe(
                        result["table"],
                        use_container_width=True
                    )

                    st.write("**Row percentages**")

                    st.dataframe(
                        (pd.crosstab(df[first_col], df[second_col], normalize="index") * 100).round(1),
                        use_container_width=True
                    )

                    if (
                        not cross_tab.empty
                        and cross_tab.to_numpy().sum() > 0
                    ):

                        max_position = np.unravel_index(
                            np.argmax(cross_tab.to_numpy()),
                            cross_tab.shape
                        )

                        row_name = cross_tab.index[
                            max_position[0]
                        ]

                        col_name = cross_tab.columns[
                            max_position[1]
                        ]

                        count = int(
                            cross_tab.iloc[max_position]
                        )

                        conclusion = (
                            f"The most frequent combination is "
                            f"'{row_name}' with '{col_name}', appearing "
                            f"{count:,} times."
                        )

                    else:

                        conclusion = (
                            "There are no valid category combinations "
                            "available for analysis."
                        )

                    st.info(
                        f"**Conclusion:** {conclusion}"
                    )

            except Exception as exc:

                st.warning(
                    f"Could not analyze the selected relationship: {exc}"
                )

    else:

        st.info(
            "Relationship analysis requires at least two columns."
        )
