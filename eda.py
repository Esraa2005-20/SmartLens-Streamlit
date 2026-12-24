import numpy as np
import pandas as pd


def _is_numeric(series):
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def build_eda_summary(df):
    """Return descriptive statistics for every numerical and categorical column."""
    rows = []
    for column in df.columns:
        series = df[column]
        non_missing = series.dropna()
        mode_values = series.mode(dropna=True)
        mode_value = mode_values.iloc[0] if not mode_values.empty else np.nan

        row = {
            "Column": str(column),
            "Data Type": str(series.dtype),
            "Count": int(series.count()),
            "Missing": int(series.isna().sum()),
            "Unique": int(series.nunique(dropna=True)),
            "Mean": np.nan,
            "Median": np.nan,
            "Mode": mode_value,
            "Std": np.nan,
            "Min": np.nan,
            "Max": np.nan,
            "Top": np.nan,
            "Top Frequency": np.nan,
        }

        if _is_numeric(series):
            row.update({
                "Mean": series.mean(),
                "Median": series.median(),
                "Std": series.std(),
                "Min": series.min(),
                "Max": series.max(),
            })
        else:
            if not non_missing.empty:
                value_counts = non_missing.value_counts()
                row["Top"] = value_counts.index[0]
                row["Top Frequency"] = int(value_counts.iloc[0])

        rows.append(row)

    return pd.DataFrame(rows)


def looks_multi_value(series, sep=";"):
    """True when many cells contain several answers separated by `sep` (e.g. 'Python;Java;SQL')."""
    text = series.dropna().astype(str)
    return len(text) > 0 and text.str.contains(sep, regex=False).mean() >= 0.10


def frequency_table(df, column, split_on=None):
    """
    Frequency of the values of one column.
    split_on=None -> every distinct cell value is counted (missing values included).
    split_on=";"  -> each answer inside a cell is counted separately, once per respondent;
                     Percentage = share of respondents who answered the question.
    """
    if split_on:
        answered = df[column].dropna().astype(str)
        answered = answered[answered.str.strip() != ""]
        items = answered.str.split(split_on, regex=False).apply(
            lambda parts: sorted({p.strip() for p in parts if p.strip()})
        ).explode().dropna()
        counts = items.value_counts()
        result = counts.rename("Count").reset_index()
        result.columns = [column, "Count"]
        result["Percentage"] = (result["Count"] / max(len(answered), 1) * 100).round(2)
        return result
    counts = df[column].value_counts(dropna=False)
    result = counts.rename("Count").reset_index()
    result.columns = [column, "Count"]
    result["Percentage"] = (result["Count"] / max(len(df), 1) * 100).round(2)
    return result


def group_analysis(df, group_column, value_column, aggregation):
    grouped = df.groupby(group_column, dropna=False)[value_column].agg(aggregation)
    return grouped.reset_index(name=f"{aggregation}_{value_column}")


def correlation_matrix(df, columns=None):
    """Calculate correlations for all numeric columns or a user-selected subset."""
    if columns is None:
        columns = df.select_dtypes(include=np.number).columns.tolist()
    selected_numeric = [
        col for col in columns
        if col in df.columns and _is_numeric(df[col])
    ]
    if len(selected_numeric) < 2:
        return pd.DataFrame()
    return df[selected_numeric].corr(method="pearson")


def relationship_analysis(df, first_column, second_column):
    """Analyze a selected pair of columns based on their data types."""
    first = df[first_column]
    second = df[second_column]
    first_numeric = _is_numeric(first)
    second_numeric = _is_numeric(second)

    if first_numeric and second_numeric:
        valid = df[[first_column, second_column]].dropna()
        corr = valid[first_column].corr(valid[second_column]) if len(valid) >= 2 else np.nan
        return {
            "type": "numeric_numeric",
            "correlation": corr,
            "table": valid[[first_column, second_column]].describe().T,
            "rows_used": len(valid),
        }

    if first_numeric != second_numeric:
        numeric_column = first_column if first_numeric else second_column
        category_column = second_column if first_numeric else first_column
        grouped = (
            df.groupby(category_column, dropna=False)[numeric_column]
            .agg(["count", "mean", "median", "std", "min", "max"])
            .reset_index()
        )
        return {
            "type": "numeric_categorical",
            "numeric_column": numeric_column,
            "category_column": category_column,
            "table": grouped,
        }

    cross_tab = pd.crosstab(
        df[first_column].fillna("Missing").astype(str),
        df[second_column].fillna("Missing").astype(str),
        margins=True,
    )
    return {"type": "categorical_categorical", "table": cross_tab}
