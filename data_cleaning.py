import numpy as np
import pandas as pd

def missing_summary(df):
    counts = df.isna().sum()
    percentages = (counts / max(len(df), 1) * 100).round(2)
    return pd.DataFrame({"Column": df.columns.astype(str), "Missing Count": counts.values, "Missing %": percentages.values})

def duplicate_summary(df):
    return int(df.duplicated().sum())

# ---------------------------------------------------------------- near duplicates
import re

def guess_id_columns(df):
    """Columns that look like identifiers (name contains 'id', or almost every text value is unique)."""
    found = []
    for col in df.columns:
        name = str(col).lower()
        is_text = not pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_datetime64_any_dtype(df[col])
        name_hit = re.search(r"(^|[^a-z])id($|[^a-z])|id$", name) is not None
        non_null = df[col].dropna()
        unique_hit = is_text and len(non_null) > 0 and non_null.nunique() >= 0.99 * len(non_null)
        if name_hit or unique_hit:
            found.append(col)
    return found

def duplicate_mask(df, ignore_columns=None, min_filled=0.2):
    """
    True for every repeated row (the first copy is kept).
    ignore_columns=None  -> rows must be completely identical.
    ignore_columns=[...] -> rows must be identical in all OTHER columns (e.g. same answers, different ID).
                            Rows that are almost empty are skipped so they are not matched by accident.
    """
    if not ignore_columns:
        return df.duplicated(keep="first")
    compare = [c for c in df.columns if c not in set(ignore_columns)]
    if not compare:
        return pd.Series(False, index=df.index)
    filled = df[compare].notna().mean(axis=1) >= min_filled
    near = df.duplicated(subset=compare, keep="first") & filled
    return near | df.duplicated(keep="first")   # completely identical rows are always included

def apply_missing_strategy(df, method, custom_value="Unknown"):
    result = df.copy()
    if method == "Do not change":
        return result
    if method == "Drop rows with missing values":
        return result.dropna()
    if method == "Drop columns with missing values":
        return result.dropna(axis=1)
    numeric = result.select_dtypes(include=np.number).columns
    if method == "Fill numerical with mean":
        for col in numeric:
            if result[col].isna().any():
                values = result[col].astype("float")
                result[col] = values.fillna(values.mean())
    elif method == "Fill numerical with median":
        for col in numeric:
            if result[col].isna().any():
                values = result[col].astype("float")
                result[col] = values.fillna(values.median())
    elif method == "Fill all columns with mode":
        for col in result.columns:
            modes = result[col].mode(dropna=True)
            if result[col].isna().any() and not modes.empty:
                result[col] = result[col].fillna(modes.iloc[0])
    elif method == "Fill with a custom value":
        for col in result.columns:
            if not result[col].isna().any():
                continue
            number = pd.to_numeric(custom_value, errors="coerce")
            if pd.api.types.is_numeric_dtype(result[col]) and pd.notna(number):
                result[col] = result[col].astype("float").fillna(number)
            else:

                result[col] = result[col].astype("string").fillna(str(custom_value))
    return result

def remove_duplicates(df, ignore_columns=None):
    return df.loc[~duplicate_mask(df, ignore_columns)].reset_index(drop=True)

def drop_columns(df, columns):
    return df.drop(columns=[c for c in columns if c in df.columns])

# ---------------------------------------------------------------- placeholders -> missing
PLACEHOLDERS = {"unknown", "n/a", "na", "null", "nan", "missing", "xx", "-", "?", "",
                "unknown_category", "not available", "undefined", "not specified"}

def _text_columns(df):
    return [c for c in df.columns
            if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c])]

def _token_set(extra=None):
    tokens = set(PLACEHOLDERS)
    for t in (extra or []):
        t = str(t).strip().lower()
        if t:
            tokens.add(t)
    return tokens

def placeholder_mask(series, extra=None):
    text = series.astype("string").str.strip().str.lower()
    return text.isin(_token_set(extra)).fillna(False).to_numpy(dtype=bool)

def _extra_for(col, extra, extra_columns):
    """The extra values typed by the user apply only to the columns the user chose."""
    return extra if (extra and extra_columns and col in extra_columns) else None

def placeholder_summary(df, extra=None, extra_columns=None):
    """How many 'Unknown / N/A / ...' cells each text column contains."""
    rows = []
    for col in _text_columns(df):
        n = int(placeholder_mask(df[col], _extra_for(col, extra, extra_columns)).sum())
        if n:
            rows.append({"Column": str(col), "Placeholder cells": n})
    return pd.DataFrame(rows, columns=["Column", "Placeholder cells"])

def placeholders_to_missing(df, extra=None, extra_columns=None):
    result = df.copy()
    for col in _text_columns(result):
        mask = placeholder_mask(result[col], _extra_for(col, extra, extra_columns))
        if mask.any():
            result[col] = result[col].mask(mask)
    return result

# ---------------------------------------------------------------- standardize text
def _standard_spelling(series):
    """Trim, collapse spaces, and give every case-insensitive value ONE spelling (the most frequent one)."""
    text = series.astype("string")
    cleaned = (text.str.strip()
                   .str.replace(r"\s+", " ", regex=True)
                   .str.replace(r"\s*;\s*", ";", regex=True))
    key = cleaned.str.lower()
    frame = pd.DataFrame({"key": key, "spelling": cleaned}).dropna()
    if frame.empty:
        return cleaned
    best = frame.groupby("key")["spelling"].agg(lambda x: x.value_counts().index[0])
    return key.map(best).astype("string")

def text_inconsistency_summary(df):
    """Per text column: cells whose spelling would change (extra spaces or different upper/lower case)."""
    rows = []
    for col in _text_columns(df):
        original = df[col].astype("string")
        fixed = _standard_spelling(df[col])
        changed = int(((original != fixed) & original.notna()).fillna(False).sum())
        if changed:
            rows.append({
                "Column": str(col),
                "Values that would change": changed,
                "Distinct before": int(original.nunique()),
                "Distinct after": int(fixed.nunique()),
            })
    return pd.DataFrame(rows, columns=["Column", "Values that would change", "Distinct before", "Distinct after"])

def standardize_text(df, columns):
    result = df.copy()
    for col in columns:
        if col in result.columns:
            result[col] = _standard_spelling(result[col])
    return result

# ------------------- valid range
def out_of_range_count(df, column, low, high):
    s = pd.to_numeric(df[column], errors="coerce")
    return int(((s < low) | (s > high)).sum())

def set_out_of_range_missing(df, column, low, high):
    result = df.copy()
    s = pd.to_numeric(result[column], errors="coerce")
    result[column] = s.mask((s < low) | (s > high))
    return result

def convert_column_type(df, column, target_type):
    """Values that cannot be converted become missing (NaN) instead of raising an error."""
    result = df.copy()
    if target_type == "String":
        result[column] = result[column].astype("string")
    elif target_type == "Integer":
        num = pd.to_numeric(result[column], errors="coerce")
        result[column] = num.round().astype("Int64")  # decimals are rounded
    elif target_type == "Float":
        result[column] = pd.to_numeric(result[column], errors="coerce")
    elif target_type == "Datetime":
        result[column] = pd.to_datetime(result[column], errors="coerce")
    elif target_type == "Category":
        result[column] = result[column].astype("category")
    return result

def conversion_loss(df, column, target_type):
    """How many currently-filled values would turn into missing after the conversion."""
    if target_type in ("String", "Category"):
        return 0
    before = int(df[column].notna().sum())
    after = int(convert_column_type(df, column, target_type)[column].notna().sum())
    return before - after

def outlier_summary(df, columns):
    rows = []
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            rows.append({"Column": col, "Lower Bound": np.nan, "Upper Bound": np.nan, "Outliers": 0})
            continue
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        rows.append({"Column": col, "Lower Bound": lower, "Upper Bound": upper, "Outliers": count})
    return pd.DataFrame(rows)

def remove_iqr_outliers(df, column):
    result = df.copy()
    series = pd.to_numeric(result[column], errors="coerce")
    valid = series.dropna()
    if valid.empty:
        return result
    q1, q3 = valid.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = series.isna() | ((series >= lower) & (series <= upper))
    return result.loc[mask].reset_index(drop=True)
