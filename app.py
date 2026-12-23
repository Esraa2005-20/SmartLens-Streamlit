
import streamlit as st
import pandas as pd

from data_loader import (
    load_dataset,
    detect_data_types,
    apply_detected_types
)
from views import (
    dashboard,
    data_quality_page,
    type_detection_page,
    explorer_page,
    cleaning_page,
    eda_page,
    visualization_page,
    preprocessing_page,
    filtering_page,
    export_page
)



# PAGE CONFIGURATION


st.set_page_config(
    page_title="SmartLens | Automated Data Analysis",
    page_icon="📊",
    layout="wide"
)


# CUSTOM CSS

st.markdown("""
<style>
    .main-header {
        font-size: 2.25rem;
        font-weight: 800;
        margin-bottom: 0.1rem;
    }

    .sub-header {
        color: #64748b;
        margin-bottom: 1.5rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(120,120,120,.07);
        padding: 12px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)



# INITIALIZE SESSION STATE


if "raw_df" not in st.session_state:
    st.session_state.raw_df = None

if "clean_df" not in st.session_state:
    st.session_state.clean_df = None

if "processed_df" not in st.session_state:
    st.session_state.processed_df = None

if "last_chart" not in st.session_state:
    st.session_state.last_chart = None

if "generated_charts" not in st.session_state:
    st.session_state.generated_charts = {}

if "uploaded_file_signature" not in st.session_state:
    st.session_state.uploaded_file_signature = None
if "detected_types" not in st.session_state:
    st.session_state.detected_types = None


# SIDEBAR


st.sidebar.title("📊 SmartLens")
st.sidebar.caption("Automated Data Analysis & Visualization Platform")

page = st.sidebar.radio(
    "Navigate",
    [
        "Dashboard",
        "Data Quality",
        "Data Type Detection",
        "Data Explorer",
        "Data Cleaning",
        "Exploratory Data Analysis",
        "Visualization",
        "Data Preprocessing",
        "Advanced Filtering",
        "Export & Download"
    ]
)

st.sidebar.divider()

uploaded = st.sidebar.file_uploader(
    "Upload a dataset",
    type=["csv", "xlsx", "xls"]
)




# DATASET UPLOAD


if uploaded is not None:

    sheet = None

    if uploaded.name.lower().endswith((".xlsx", ".xls")):
        sheet = st.sidebar.selectbox("Sheet", pd.ExcelFile(uploaded).sheet_names)

    file_signature = (uploaded.name, uploaded.size, sheet)

    if file_signature != st.session_state.uploaded_file_signature:

        try:
            uploaded.seek(0)

            df_uploaded = load_dataset(uploaded, sheet)

            # Keep the original dataset unchanged
            st.session_state.raw_df = df_uploaded.copy()

            # Automatically detect data types
            detected_types = detect_data_types(df_uploaded)

            # Select safe automatic conversions
            type_mapping = {}

            for _, row in detected_types.iterrows():

                column = row["Column"]
                suggested_type = row["Suggested Type"]

                if (
                    row["Needs Conversion"]
                    and suggested_type in ["integer", "float", "datetime"]
                ):
                    type_mapping[column] = suggested_type

            # Apply detected conversions
            if type_mapping:
                converted_df = apply_detected_types(
                    df_uploaded,
                    type_mapping
                )
            else:
                converted_df = df_uploaded.copy()

            st.session_state.clean_df = converted_df

            # Save detection report
            st.session_state.detected_types = detected_types

            st.session_state.processed_df = None
            st.session_state.last_chart = None
            st.session_state.generated_charts = {}

            st.session_state.uploaded_file_signature = file_signature

            st.sidebar.success(f"Loaded: {uploaded.name}")

        except Exception as exc:
            st.sidebar.error(f"Could not process this file: {exc}")



# INITIAL PAGE BEFORE UPLOADING A DATASET


if st.session_state.raw_df is None:

    st.markdown(
        '<div class="main-header">SmartLens</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-header">Upload a CSV or Excel dataset to explore, clean, analyze, visualize and export it.</div>',
        unsafe_allow_html=True
    )

    st.info("Start by uploading a CSV or Excel file from the sidebar.")

    st.subheader("Platform capabilities")

    cols = st.columns(3)

    cards = [
        (
            " Data Explorer",
            "Preview rows, columns, data types and descriptive statistics."
        ),
        (
            " Data Cleaning",
            "Handle missing values, duplicates, data types and IQR outliers."
        ),
        (
            " EDA & Charts",
            "Explore statistics, frequencies, groups, correlations and charts."
        ),
        (
            " Preprocessing",
            "Apply encoding and feature scaling to selected columns."
        ),
        (
            " Advanced Filtering",
            "Filter data using numerical, categorical, date and text conditions."
        ),
        (
            " Export",
            "Download cleaned/processed data and analysis reports."
        )
    ]

    for i, (title, desc) in enumerate(cards):

        with cols[i % 3]:
            st.markdown(f"**{title}**")
            st.write(desc)

    st.stop()



# GET CURRENT DATASETS


raw_df = st.session_state.raw_df

if st.session_state.clean_df is None:
    st.session_state.clean_df = raw_df.copy()

df = st.session_state.clean_df

if st.session_state.get("processed_source") is not df:
    st.session_state.processed_df = None
    st.session_state.processed_source = df



# PAGE HEADER


st.markdown(
    f'<div class="main-header">{page}</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-header">Your dataset is analyzed dynamically. No fixed column names are required.</div>',
    unsafe_allow_html=True
)


# PAGE ROUTER  (each page lives in its own module in views/)


PAGE_RENDERERS = {
    "Dashboard": dashboard.render,
    "Data Quality": data_quality_page.render,
    "Data Type Detection": type_detection_page.render,
    "Data Explorer": explorer_page.render,
    "Data Cleaning": cleaning_page.render,
    "Exploratory Data Analysis": eda_page.render,
    "Visualization": visualization_page.render,
    "Data Preprocessing": preprocessing_page.render,
    "Advanced Filtering": filtering_page.render,
    "Export & Download": export_page.render,
}

PAGE_RENDERERS[page](df, raw_df)
