"""Page: Data Type Detection"""

import streamlit as st


from views._common import require_data


def render(df, raw_df):
    require_data(df)

    st.subheader("Automatic Data Type Detection")

    st.write(
        "SmartLens automatically detects possible data types "
        "and applies safe conversions to the working dataset."
    )

    detected_types = st.session_state.detected_types

    if detected_types is not None:

        st.dataframe(
            detected_types,
            use_container_width=True,
            hide_index=True
        )

        converted_count = sum(
            1 for column in detected_types["Column"]
            if (
                column in df.columns
                and str(df[column].dtype) !=
                str(raw_df[column].dtype)
            )
        )

        col1, col2 = st.columns(2)

        col1.metric("Detected Columns", len(detected_types))

        col2.metric(
            "Automatically Converted Columns",
            converted_count
        )

        st.success(
            "Automatic data type detection completed."
        )

        st.caption(
            "The original uploaded dataset remains unchanged. "
            "Safe conversions are applied to the working dataset."
        )

    else:

        st.info("Upload a dataset to detect its data types.")
