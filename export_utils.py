
from io import BytesIO
import pandas as pd

from data_loader import dataset_profile
from data_cleaning import missing_summary


# Export dataset to Excel
def make_excel(df):
    df = df.copy()
    for col in df.select_dtypes(include=["datetimetz"]).columns:
        df[col] = df[col].dt.tz_localize(None)

    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Data")

    return output.getvalue()


# Generate HTML analysis report
def make_html_report(df, original_df):
    profile = dataset_profile(df)
    missing = missing_summary(df)

    missing_html = missing.to_html(index=False, border=0)
    stats_html = df.describe(include="all").T.to_html(border=0)

    html = f"""
    <!doctype html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>Data Analysis Report</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 40px;
                color: #1f2937;
            }}
            h1, h2 {{
                color: #0f4c81;
            }}
            table {{
                border-collapse: collapse;
                width: 100%;
                margin: 16px 0;
            }}
            th, td {{
                border: 1px solid #ddd;
                padding: 8px;
                text-align: left;
            }}
            th {{
                background: #eef3f8;
            }}
            .metric {{
                display: inline-block;
                padding: 14px;
                margin: 5px;
                background: #f1f5f9;
                border-radius: 8px;
            }}
        </style>
    </head>
    <body>
        <h1>Automated Data Analysis Report</h1>
        <p>Generated from the current dataset.</p>

        <div class="metric"><b>Rows:</b> {profile['rows']}</div>
        <div class="metric"><b>Columns:</b> {profile['columns']}</div>
        <div class="metric"><b>Missing cells:</b> {profile['missing_cells']}</div>
        <div class="metric"><b>Duplicate rows:</b> {profile['duplicate_rows']}</div>

        <h2>Missing Values by Column</h2>
        {missing_html}

        <h2>Descriptive Statistics</h2>
        {stats_html}

        <h2>Data Types</h2>
        {pd.DataFrame({
            'Column': df.columns.astype(str),
            'Data type': df.dtypes.astype(str).values
        }).to_html(index=False, border=0)}
    </body>
    </html>
    """

    return html


# Generate PDF analysis report
def make_pdf_report(df, original_df=None):

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle
    )
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm

    if df is None or df.empty:
        raise ValueError("Cannot generate a report for an empty dataset.")

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm
    )

    styles = getSampleStyleSheet()
    elements = []

    # Report title
    elements.append(
        Paragraph("SmartLens - Data Quality Report", styles["Title"])
    )
    elements.append(Spacer(1, 15))

    # Dataset overview
    elements.append(
        Paragraph("1. Dataset Overview", styles["Heading2"])
    )

    overview_data = [
        ["Metric", "Value"],
        ["Rows", str(df.shape[0])],
        ["Columns", str(df.shape[1])],
        ["Missing Values", str(int(df.isna().sum().sum()))],
        ["Duplicate Rows", str(int(df.duplicated().sum()))]
    ]

    overview_table = Table(overview_data)
    overview_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightblue),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 6)
    ]))

    elements.append(overview_table)
    elements.append(Spacer(1, 15))

    # Compare original and cleaned datasets
    if original_df is not None:

        elements.append(
            Paragraph("2. Before and After Cleaning", styles["Heading2"])
        )

        comparison_data = [
            ["Metric", "Original", "Cleaned"],
            ["Rows", str(len(original_df)), str(len(df))],
            [
                "Missing Values",
                str(int(original_df.isna().sum().sum())),
                str(int(df.isna().sum().sum()))
            ],
            [
                "Duplicate Rows",
                str(int(original_df.duplicated().sum())),
                str(int(df.duplicated().sum()))
            ]
        ]

        comparison_table = Table(comparison_data)
        comparison_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightblue),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 6)
        ]))

        elements.append(comparison_table)
        elements.append(Spacer(1, 15))

    # Column information
    elements.append(
        Paragraph("3. Column Information", styles["Heading2"])
    )

    column_data = [
        ["Column", "Data Type", "Missing Values"]
    ]

    for column in df.columns:
        column_data.append([
            str(column),
            str(df[column].dtype),
            str(int(df[column].isna().sum()))
        ])

    column_table = Table(column_data, repeatRows=1)
    column_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightblue),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 5)
    ]))

    elements.append(column_table)

    # Descriptive statistics for numerical columns
    numeric = df.select_dtypes(include="number")

    if not numeric.empty:

        elements.append(Spacer(1, 15))
        elements.append(
            Paragraph("4. Descriptive Statistics", styles["Heading2"])
        )

        stats_data = [["Column", "Mean", "Median", "Std", "Min", "Max"]]

        for column in numeric.columns:
            values = numeric[column].dropna().astype(float)
            stats_data.append([str(column)] + [
                f"{number:,.2f}"
                for number in (values.mean(), values.median(), values.std(),
                               values.min(), values.max())
            ])

        stats_table = Table(stats_data, repeatRows=1)
        stats_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightblue),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8)
        ]))

        elements.append(stats_table)

    # Build PDF
    document.build(elements)

    buffer.seek(0)

    return buffer.getvalue()
