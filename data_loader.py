
from io import BytesIO
import pandas as pd

from data_cleaning import PLACEHOLDERS


def load_dataset(uploaded_file, sheet=None):
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    if name.endswith(".csv"):
        # Try common encodings and let pandas infer the delimiter.
        last_error = None

        for encoding in ["utf-8", "utf-8-sig", "cp1252", "latin1"]:
            try:
                return pd.read_csv(
                    BytesIO(data),
                    encoding=encoding,
                    sep=None,
                    engine="python"
                )
            except Exception as exc:
                last_error = exc

        raise ValueError(f"CSV reading failed: {last_error}")

    if name.endswith((".xlsx", ".xls")):
        book = pd.ExcelFile(BytesIO(data))

        return pd.read_excel(
            book,
            sheet_name=sheet or book.sheet_names[0]
        )

    raise ValueError("Unsupported file type. Upload CSV or Excel.")


def dataset_profile(df):
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": float(
            df.memory_usage(deep=True).sum() / (1024 ** 2)
        ),
    }


def detect_data_types(df):
    """
    Detect possible data types and suggest safe conversions.
    Does not modify the original dataset.
    """

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    suggestions = []

    for column in df.columns:

        current_type = str(df[column].dtype)
        suggested_type = current_type

        if (
            current_type == "object"
            or pd.api.types.is_string_dtype(df[column])
        ):

            values = df[column].dropna().astype(str).str.strip()
            values = values[~values.str.lower().isin(PLACEHOLDERS)]

            if len(values) == 0:
                suggested_type = "string"

            else:
                # Numbers are checked first, so text such as "2020" is not read as a date
                numbers = pd.to_numeric(values, errors="coerce")

                if numbers.notna().all():

                    if (numbers % 1 == 0).all():
                        suggested_type = "integer"
                    else:
                        suggested_type = "float"

                # Check whether all values represent dates
                elif pd.to_datetime(values, errors="coerce").notna().all():
                    suggested_type = "datetime"

                else:
                    suggested_type = "string"

        suggestions.append({
            "Column": column,
            "Current Type": current_type,
            "Suggested Type": suggested_type,
            "Needs Conversion": suggested_type != current_type
        })

    return pd.DataFrame(suggestions)


def apply_detected_types(df, type_mapping):
    """
    Apply safe data type conversions.
    Returns a new DataFrame without changing the original.
    """

    if df is None or df.empty:
        raise ValueError("Dataset is empty.")

    converted_df = df.copy()

    for column, target_type in type_mapping.items():

        if column not in converted_df.columns:
            continue

        try:

            if target_type == "integer":

                converted_df[column] = pd.to_numeric(
                    converted_df[column],
                    errors="coerce"
                ).astype("Int64")

            elif target_type == "float":

                converted_df[column] = pd.to_numeric(
                    converted_df[column],
                    errors="coerce"
                ).astype(float)

            elif target_type == "datetime":

                converted_df[column] = pd.to_datetime(
                    converted_df[column],
                    errors="coerce"
                )

            elif target_type == "string":

                converted_df[column] = converted_df[column].astype(
                    "string"
                )

            elif target_type == "category":

                converted_df[column] = converted_df[column].astype(
                    "category"
                )

            else:
                raise ValueError(
                    f"Unsupported target type: {target_type}"
                )

        except (ValueError, TypeError) as error:

            raise ValueError(
                f"Could not convert column '{column}': {error}"
            ) from error

    return converted_df
