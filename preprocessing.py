import numpy as np
import pandas as pd

try:
    from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
except Exception:  # scikit-learn missing or blocked by the OS (e.g. Windows Application Control)
    # Same behaviour as scikit-learn, written with numpy so the app still runs.
    class LabelEncoder:
        """Sorted categories -> 0..n-1 (same as sklearn.LabelEncoder)."""
        def fit_transform(self, values):
            self.classes_, codes = np.unique(np.asarray(values, dtype=object).astype(str), return_inverse=True)
            return codes

    class StandardScaler:
        """(x - mean) / std, population std (ddof=0), constant column -> 0."""
        def fit_transform(self, X):
            X = np.asarray(X, dtype=float)
            std = X.std(axis=0)
            std[std == 0] = 1.0
            return (X - X.mean(axis=0)) / std

    class MinMaxScaler:
        """(x - min) / (max - min) in [0, 1], constant column -> 0."""
        def fit_transform(self, X):
            X = np.asarray(X, dtype=float)
            rng = X.max(axis=0) - X.min(axis=0)
            rng[rng == 0] = 1.0
            return (X - X.min(axis=0)) / rng

def preprocess_data(df, missing_choice, encoding_choice, encoding_cols, scaling_choice, scaling_cols):
    result = df.copy()
    if missing_choice == "Drop rows":
        result = result.dropna()
    elif missing_choice == "Fill numerical with mean":
        for col in result.select_dtypes(include=np.number).columns:
            values = result[col].astype("float")
            result[col] = values.fillna(values.mean())
    elif missing_choice == "Fill numerical with median":
        for col in result.select_dtypes(include=np.number).columns:
            values = result[col].astype("float")
            result[col] = values.fillna(values.median())
    elif missing_choice == "Fill with mode":
        for col in result.columns:
            modes = result[col].mode(dropna=True)
            if result[col].isna().any() and not modes.empty:
                result[col] = result[col].fillna(modes.iloc[0])

    if encoding_choice == "Label Encoding":
        for col in encoding_cols:
            values = result[col].astype("string").fillna("Missing")
            encoder = LabelEncoder()
            result[col] = encoder.fit_transform(values)
    elif encoding_choice == "One-Hot Encoding" and encoding_cols:
        result = pd.get_dummies(result, columns=encoding_cols, dummy_na=False, dtype=int)

    valid_scale_cols = [c for c in scaling_cols if c in result.columns]
    if scaling_choice in ["StandardScaler", "MinMaxScaler"] and valid_scale_cols:
        # Scaling requires numeric values; convert selected columns safely.
        for col in valid_scale_cols:
            result[col] = pd.to_numeric(result[col], errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
            if result[col].isna().any():
                result[col] = result[col].fillna(result[col].median())
        scaler = StandardScaler() if scaling_choice == "StandardScaler" else MinMaxScaler()
        result[valid_scale_cols] = scaler.fit_transform(result[valid_scale_cols])
    return result
