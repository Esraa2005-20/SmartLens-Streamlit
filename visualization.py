import pandas as pd
import plotly.express as px

from eda import looks_multi_value


def _value_counts(df, column):
    values = df[column].astype("string").fillna("Missing")
    if looks_multi_value(values):
        values = values.str.split(";").explode().str.strip()
    return values.value_counts().head(20).rename_axis(column).reset_index(name="Count")

def make_chart(df, chart_type, x_col=None, y_col=None):
    if chart_type == "Histogram":
        return px.histogram(df, x=x_col, title=f"Distribution of {x_col}")
    if chart_type == "Bar Chart":
        if y_col:
            grouped = df.groupby(x_col, dropna=False)[y_col].mean().reset_index()
            return px.bar(grouped, x=x_col, y=y_col, title=f"Average {y_col} by {x_col}")
        counts = _value_counts(df, x_col)
        return px.bar(counts, x=x_col, y="Count", title=f"Count by {x_col}")
    if chart_type == "Pie Chart":
        counts = _value_counts(df, x_col)
        return px.pie(counts, names=x_col, values="Count", title=f"Distribution of {x_col}")
    if chart_type == "Box Plot":
        return px.box(df, y=x_col, title=f"Box Plot of {x_col}")
    if chart_type == "Scatter Plot":
        return px.scatter(df, x=x_col, y=y_col, title=f"{y_col} vs {x_col}")
    if chart_type == "Line Chart":
        ordered = df.sort_values(by=x_col)
        return px.line(ordered, x=x_col, y=y_col, markers=True, title=f"{y_col} over {x_col}")
    if chart_type == "Correlation Heatmap":
        corr = df.select_dtypes(include="number").corr(numeric_only=True)
        return px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r",
                         zmin=-1, zmax=1, title="Correlation Heatmap")
    raise ValueError("Unknown chart type.")
