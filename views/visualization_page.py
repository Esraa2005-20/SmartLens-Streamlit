"""Page: Visualization"""

import streamlit as st
import numpy as np

from visualization import make_chart

from views._common import require_data


def render(df, raw_df):
    require_data(df)

    chart_type = st.selectbox(
        "Chart type",
        [
            "Histogram",
            "Bar Chart",
            "Pie Chart",
            "Box Plot",
            "Scatter Plot",
            "Line Chart",
            "Correlation Heatmap"
        ]
    )

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    all_cols = df.columns.tolist()

    x_col = None
    y_col = None

    heatmap_cols = []

    if chart_type in ["Histogram", "Box Plot"]:

        target = st.selectbox(
            "Select column",
            all_cols if chart_type == "Histogram" else numeric_cols
        )

        x_col = target

    elif chart_type in ["Pie Chart", "Bar Chart"]:

        target = st.selectbox(
            "Category column",
            all_cols
        )

        x_col = target

        if chart_type == "Bar Chart" and numeric_cols:

            y_col = st.selectbox(
                "Optional numeric value (leave blank for counts)",
                ["(Count rows)"] + numeric_cols
            )

            if y_col == "(Count rows)":
                y_col = None

    elif chart_type in ["Scatter Plot", "Line Chart"]:

        x_options = numeric_cols
        if chart_type == "Line Chart":
            x_options = df.select_dtypes(
                include=["datetime", "datetimetz"]
            ).columns.tolist() + numeric_cols

        if not numeric_cols or len(x_options) < 2:

            st.warning(
                f"{chart_type} requires a numerical Y column and a second column for the X axis."
            )

        else:

            x_col = st.selectbox(
                "X-axis",
                x_options
            )

            y_col = st.selectbox(
                "Y-axis",
                [c for c in numeric_cols if c != x_col]
            )

            if chart_type == "Line Chart":

                st.caption(
                    "For a meaningful line chart, choose an ordered or time-based X-axis."
                )

    elif chart_type == "Correlation Heatmap":

        heatmap_cols = st.multiselect(
            "Numerical columns",
            numeric_cols,
            default=numeric_cols
        )

        if len(heatmap_cols) < 2:

            st.warning(
                "Correlation Heatmap requires at least two numerical columns."
            )

    heatmap_blocked = chart_type == "Correlation Heatmap" and len(heatmap_cols) < 2
    box_blocked = chart_type == "Box Plot" and not numeric_cols
    xy_blocked = chart_type in ["Scatter Plot", "Line Chart"] and y_col is None

    if st.button("Generate chart", type="primary", disabled=heatmap_blocked or box_blocked or xy_blocked):

        try:

            fig = make_chart(
                df[heatmap_cols] if chart_type == "Correlation Heatmap" else df,
                chart_type,
                x_col=x_col,
                y_col=y_col
            )

            st.session_state.last_chart = fig

            # keep every generated chart so it can be downloaded from Export & Download
            chart_title = (fig.layout.title.text or chart_type) if fig.layout.title else chart_type
            st.session_state.generated_charts[chart_title] = fig

        except Exception as exc:

            st.error(
                f"Could not generate chart: {exc}"
            )

    if st.session_state.last_chart is not None:

        st.plotly_chart(
            st.session_state.last_chart,
            use_container_width=True
        )

        chart_html = (
            st.session_state.last_chart
            .to_html(
                include_plotlyjs="cdn",
                full_html=True
            )
            .encode("utf-8")
        )

        st.download_button(
            "Download visualization (HTML)",
            chart_html,
            "visualization.html",
            "text/html"
        )
