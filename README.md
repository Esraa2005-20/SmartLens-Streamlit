# SmartLens: Project Documentation

Automated Data Analysis & Visualization Platform (Streamlit).

## Overview
Upload a CSV or Excel file, then explore, clean, analyze, visualize, preprocess and export it. Column names and types are read from the file, so new datasets need no code changes.

## Stack
Streamlit, Pandas, NumPy, Plotly, scikit-learn (NumPy fallback), openpyxl, ReportLab.

## Structure
- `app.py`: upload, type detection, navigation
- `views/`: one module per page
- `data_loader.py`, `data_cleaning.py`: loading and cleaning
- `eda.py`, `visualization.py`, `preprocessing.py`: analysis, charts, encoding and scaling
- `data_quality.py`, `export_utils.py`: quality report and exports

## Sections
Dashboard, Data Quality, Data Type Detection, Data Explorer, Data Cleaning, EDA, Visualization, Data Preprocessing, Advanced Filtering, Export & Download.

## Features
- Cleaning: missing values and placeholders, text standardization, exact and near duplicates, type conversion, IQR outliers, valid ranges
- EDA: descriptive statistics, frequencies, group-by, correlation, relationships
- Charts: histogram, bar, pie, box, scatter, line, correlation heatmap
- Preprocessing: Label and One-Hot encoding, StandardScaler, MinMaxScaler
- Export: CSV, Excel, HTML and PDF reports, HTML charts

## Setup (Windows PowerShell)
```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
- Data is held in memory, so very large files may be slow.
- Label Encoding integers do not imply order.
- Outlier removal deletes whole rows.
- Resetting cleaning restores the upload without automatic type conversions.
