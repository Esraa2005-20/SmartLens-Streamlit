"""Page: Export & Download"""

import io
import zipfile

import streamlit as st

from export_utils import make_excel, make_html_report, make_pdf_report

from views._common import require_data


def render(df, raw_df):
    require_data(df)

    st.subheader("Download datasets")

    # Download cleaned dataset as CSV
    st.download_button(
        "Download cleaned dataset (CSV)",
        df.to_csv(index=False).encode("utf-8-sig"),
        "cleaned_dataset.csv",
        "text/csv"
    )

    # Download cleaned dataset as Excel
    st.download_button(
        "Download cleaned dataset (Excel)",
        make_excel(df),
        "cleaned_dataset.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    # Download preprocessed dataset if available
    if st.session_state.processed_df is not None:

        processed = st.session_state.processed_df

        st.download_button(
            "Download preprocessed dataset (CSV)",
            processed.to_csv(index=False).encode("utf-8-sig"),
            "preprocessed_dataset.csv",
            "text/csv"
        )

        st.download_button(
            "Download preprocessed dataset (Excel)",
            make_excel(processed),
            "preprocessed_dataset.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    # Analysis reports
    st.divider()

    st.subheader("Analysis report")

    # HTML report
    report = make_html_report(
        df,
        st.session_state.raw_df
    )

    st.download_button(
        "Download analysis report (HTML)",
        report.encode("utf-8"),
        "analysis_report.html",
        "text/html"
    )

    # PDF report
    pdf_report = make_pdf_report(
        df,
        st.session_state.raw_df
    )

    st.download_button(
        "Download analysis report (PDF)",
        data=pdf_report,
        file_name="analysis_report.pdf",
        mime="application/pdf"
    )

    st.subheader("Generated visualizations")

    charts = st.session_state.get("generated_charts", {})

    if not charts:
        st.info(
            "No charts yet. Create charts in the Visualization section "
            "and they will be listed here for download."
        )
    else:
        st.caption(f"{len(charts)} chart(s) generated in this session.")

        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for number, (title, fig) in enumerate(charts.items(), start=1):
                html_bytes = fig.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8")
                safe_name = "".join(ch if ch.isalnum() or ch in " _-" else "_" for ch in title).strip()[:60] or "chart"
                archive.writestr(f"{number:02d}_{safe_name}.html", html_bytes)

                st.download_button(
                    f"Download: {title} (HTML)",
                    html_bytes,
                    f"{number:02d}_{safe_name}.html",
                    "text/html",
                    key=f"dl_chart_{number}"
                )

        if len(charts) > 1:
            st.download_button(
                "Download all generated visualizations (ZIP)",
                zip_buffer.getvalue(),
                "visualizations.zip",
                "application/zip",
                key="dl_all_charts"
            )
