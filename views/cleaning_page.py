"""Page: Data Cleaning"""

import streamlit as st
import numpy as np

from data_cleaning import (
    missing_summary, outlier_summary, apply_missing_strategy,
    remove_duplicates, convert_column_type, remove_iqr_outliers,
    guess_id_columns, duplicate_mask, placeholder_summary,
    placeholders_to_missing, conversion_loss,
    text_inconsistency_summary, standardize_text,
    out_of_range_count, set_out_of_range_missing
)

from views._common import require_data


def render(df, raw_df):
    require_data(df)

    if st.session_state.get("flash"):
        st.success(st.session_state.pop("flash"))

    top_a, top_b = st.columns([3, 1])
    top_a.caption(
        f"Working dataset: {len(df):,} rows × {df.shape[1]} columns. "
        "Every change is applied to this working copy; the uploaded file is never modified."
    )
    if top_b.button("Reset to original data", key="reset_clean"):
        st.session_state.clean_df = raw_df.copy()
        st.session_state.flash = "Cleaning was reset to the original uploaded data."
        st.rerun()

    CLEANING_OPERATIONS = [
        "1. Detect and handle missing values",
        "2. Standardize text",
        "3. Detect and remove duplicate rows",
        "4. Convert column data types",
        "5. Detect outliers (IQR)"
    ]

    chosen_op = st.radio(
        "Which cleaning operation do you want to use?",
        CLEANING_OPERATIONS,
        key="clean_op",
        horizontal=True,
        help="Choose one operation at a time. Only the chosen operation is shown below."
    )

    if chosen_op == CLEANING_OPERATIONS[0]:

        st.subheader("1. Missing values")

        miss = missing_summary(df)

        st.dataframe(
            miss,
            use_container_width=True
        )

        extra_text = st.text_input(
            "Other values to treat as missing (optional, separate them with commas)",
            key="extra_missing_tokens",
            help="Example: 999, -1, none. Cells with exactly these values (any upper/lower case) are counted too."
        )
        extra_tokens = [t.strip() for t in extra_text.split(",") if t.strip()]

        extra_columns = []

        if extra_tokens:
            extra_columns = st.multiselect(
                "Apply these extra values to which column(s)?",
                df.columns.tolist(),
                key="extra_missing_cols",
                help="Extra values are applied only to the columns you choose, so a valid value such as 5 in another column is never touched."
            )

        placeholders = placeholder_summary(df, extra_tokens, extra_columns)

        if not placeholders.empty:

            total_ph = int(placeholders["Placeholder cells"].sum())

            st.warning(
                f"{total_ph:,} cells contain text such as 'Unknown' or 'N/A' (or the extra values you typed). "
                "They are not counted as missing above because they are written as text."
            )

            with st.expander("Which columns contain them?"):
                st.dataframe(placeholders, use_container_width=True)

            if st.button("Convert 'Unknown' / 'N/A' cells to missing values", key="ph_to_missing"):
                st.session_state.clean_df = placeholders_to_missing(df, extra_tokens, extra_columns)
                st.session_state.flash = (
                    f"{total_ph:,} cells were converted to missing values. "
                    "They now appear in the table above and can be handled below."
                )
                st.rerun()

        with st.form("missing_form"):

            missing_method = st.selectbox(
                "How should missing values be handled?",
                [
                    "Do not change",
                    "Drop rows with missing values",
                    "Drop columns with missing values",
                    "Fill numerical with mean",
                    "Fill numerical with median",
                    "Fill all columns with mode",
                    "Fill with a custom value"
                ]
            )

            custom_value = st.text_input(
                "Custom fill value (used only for custom strategy)",
                value="Unknown"
            )

            submitted_missing = st.form_submit_button(
                "Apply missing-value strategy"
            )

        if submitted_missing:

            try:

                st.session_state.clean_df = apply_missing_strategy(
                    df,
                    missing_method,
                    custom_value
                )

                st.success("Missing-value operation applied.")
                st.rerun()

            except Exception as exc:
                st.error(str(exc))

    if chosen_op == CLEANING_OPERATIONS[1]:

        st.divider()

        st.subheader("2. Standardize text")

        st.caption(
            "Makes the same value look the same everywhere: removes extra spaces and uses one spelling "
            "for values that differ only in upper/lower case (for example 'germany', 'Germany ' and 'GERMANY' become 'Germany')."
        )

        inconsistent = text_inconsistency_summary(df)

        if inconsistent.empty:
            st.success("No inconsistent text formatting was found.")
        else:
            st.warning(
                f"{len(inconsistent)} column(s) contain values that differ only by spaces or letter case."
            )
            st.dataframe(inconsistent, use_container_width=True)

            cols_to_standardize = st.multiselect(
                "Columns to standardize",
                inconsistent["Column"].tolist(),
                default=inconsistent["Column"].tolist(),
                key="std_text_cols"
            )

            if st.button("Standardize text in selected columns", disabled=not cols_to_standardize, key="std_text_btn"):
                st.session_state.clean_df = standardize_text(df, cols_to_standardize)
                st.session_state.flash = (
                    f"Text was standardized in {len(cols_to_standardize)} column(s)."
                )
                st.rerun()

    if chosen_op == CLEANING_OPERATIONS[2]:

        st.divider()

        st.subheader("3. Duplicate rows")

        dup_mode = st.radio(
            "What counts as a duplicate?",
            [
                "Completely identical rows",
                "Identical except the ID column(s)"
            ],
            key="dup_mode",
            help=(
                "The second option finds repeated answers that were saved with a different ID "
                "(for example 22143 and 22143_DUP)."
            )
        )

        ignore_ids = None

        if dup_mode == "Identical except the ID column(s)":

            guessed_ids = guess_id_columns(df)

            ignore_ids = st.multiselect(
                "ID column(s) to ignore when comparing rows",
                df.columns.tolist(),
                default=guessed_ids,
                key="dup_id_cols"
            )

            if not ignore_ids:
                st.info("Choose at least one ID column, or use 'Completely identical rows'.")

        dup_count = int(duplicate_mask(df, ignore_ids).sum()) if (ignore_ids or dup_mode == "Completely identical rows") else 0

        st.metric("Duplicate rows detected", dup_count)

        if dup_count > 0:

            with st.expander("Preview the duplicate rows"):
                st.dataframe(
                    df.loc[duplicate_mask(df, ignore_ids)].head(50),
                    use_container_width=True
                )

        if st.button("Remove duplicate rows", disabled=dup_count == 0):

            st.session_state.clean_df = remove_duplicates(df, ignore_ids)
            st.session_state.flash = f"{dup_count:,} duplicate rows were removed."
            st.rerun()

    if chosen_op == CLEANING_OPERATIONS[3]:

        st.divider()

        st.subheader("4. Convert column data type")

        col = st.selectbox(
            "Select a column",
            df.columns.tolist(),
            key="convert_col"
        )

        target_type = st.selectbox(
            "Convert to",
            ["String", "Integer", "Float", "Datetime", "Category"],
            key="convert_type"
        )

        lost = 0
        try:
            lost = conversion_loss(df, col, target_type)
        except Exception:
            lost = 0

        if lost > 0:
            st.warning(
                f"{lost:,} values in '{col}' are not valid {target_type.lower()} values "
                "(for example the word 'unknown'). They will become missing values."
            )
        else:
            st.caption(f"Current type of '{col}': {df[col].dtype}. No values will be lost.")

        if st.button("Convert selected column"):

            try:

                st.session_state.clean_df = convert_column_type(
                    df,
                    col,
                    target_type
                )

                st.session_state.flash = f"{col} converted to {target_type}."
                st.rerun()

            except Exception as exc:
                st.error(f"Conversion failed: {exc}")

    if chosen_op == CLEANING_OPERATIONS[4]:

        st.divider()

        st.subheader("5. Outliers (IQR method)")

        numeric_cols = df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_cols:

            out = outlier_summary(df, numeric_cols)

            st.dataframe(
                out,
                use_container_width=True
            )

            selected_outlier_col = st.selectbox(
                "Select numeric column to remove outliers from",
                numeric_cols
            )

            if st.button("Remove outlier rows from selected column"):

                st.session_state.clean_df = remove_iqr_outliers(
                    df,
                    selected_outlier_col
                )

                st.success("Rows outside the IQR bounds were removed.")
                st.rerun()

        else:

            st.info(
                "IQR outlier detection requires at least one numerical column."
            )

        st.divider()

        with st.expander("Optional: valid range (turn impossible values into missing values)"):

            st.caption(
                "Use this when you know which values are impossible, for example years of experience below 0 "
                "or above 60. Values outside the range become missing values."
            )

            range_cols = df.select_dtypes(include=np.number).columns.tolist()

            if range_cols:

                r_col = st.selectbox("Numerical column", range_cols, key="range_col")

                r_series = df[r_col].dropna()
                r_min = float(r_series.min()) if not r_series.empty else 0.0
                r_max = float(r_series.max()) if not r_series.empty else 0.0

                st.caption(f"Current values in '{r_col}' go from {r_min:,.2f} to {r_max:,.2f}.")

                r_a, r_b = st.columns(2)

                low = r_a.number_input("Smallest valid value", value=r_min, key=f"range_low_{r_col}")
                high = r_b.number_input("Largest valid value", value=r_max, key=f"range_high_{r_col}")

                n_out = out_of_range_count(df, r_col, low, high) if low <= high else 0

                if low > high:
                    st.error("The smallest valid value must not be larger than the largest one.")
                else:
                    st.metric("Values outside the range", n_out)

                if st.button("Set values outside the range to missing", disabled=(n_out == 0 or low > high), key="range_btn"):
                    st.session_state.clean_df = set_out_of_range_missing(df, r_col, low, high)
                    st.session_state.flash = f"{n_out:,} values in '{r_col}' were set to missing."
                    st.rerun()

            else:
                st.info("The valid-range rule needs at least one numerical column.")

    st.caption(
        "Cleaning changes are applied to the working dataset. "
        "The original uploaded dataset remains available in session memory."
    )
