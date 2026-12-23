
import pandas as pd
import numpy as np


def generate_quality_report(df):
    """
    Generate a complete data quality report.
    """

    if df is None or df.empty:
        raise ValueError("Dataset is empty. Please upload valid data.")

    report = []

    total_rows = len(df)

    for column in df.columns:

        missing_count = int(df[column].isna().sum())
        missing_percentage = round(
            (missing_count / total_rows) * 100, 2
        )

        unique_count = int(df[column].nunique(dropna=True))

        is_constant = unique_count <= 1

        outlier_count = 0

        if pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_bool_dtype(df[column]):
            values = df[column].dropna()

            if len(values) >= 4:
                q1 = values.quantile(0.25)
                q3 = values.quantile(0.75)
                iqr = q3 - q1

                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr

                outlier_count = int(
                    ((values < lower_bound) |
                     (values > upper_bound)).sum()
                )

        report.append({
            "Column": column,
            "Data Type": str(df[column].dtype),
            "Missing Values": missing_count,
            "Missing %": missing_percentage,
            "Unique Values": unique_count,
            "Duplicates": int(df.duplicated().sum()),
            "Outliers": outlier_count,
            "Constant Column": is_constant
        })

    return pd.DataFrame(report)


def calculate_quality_score(df):
    """
    Calculate an indicative data quality score.
    """

    if df is None or df.empty:
        return 0

    total_cells = df.shape[0] * df.shape[1]

    if total_cells == 0:
        return 0

    missing_cells = int(df.isna().sum().sum())

    duplicate_rows = int(df.duplicated().sum())

    missing_penalty = (missing_cells / total_cells) * 100

    duplicate_penalty = (
        (duplicate_rows / len(df)) * 100
    )

    score = 100 - missing_penalty - duplicate_penalty

    return round(max(0, min(100, score)), 2)
