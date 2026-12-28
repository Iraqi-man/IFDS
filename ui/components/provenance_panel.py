"""Streamlit panel for EXIF details and Content Credentials."""
from __future__ import annotations

import streamlit as st

from src.provenance import read_content_credentials, read_exif

_VALIDATION_TEXT = {
    "Trusted": "The signature checks passed and the signer is on a configured trust list.",
    "Valid": "The signature checks passed, but the signer's identity was not confirmed as trusted.",
    "Invalid": "The credentials failed validation. Treat them with caution.",
}


def _table(values: dict[str, str]) -> None:
    st.dataframe(
        [{"Field": key, "Value": value} for key, value in values.items()],
        use_container_width=True,
        hide_index=True,
    )


def render_provenance(data: bytes, filename: str) -> None:
    with st.expander("Provenance: file details and Content Credentials"):
        st.caption("Information only. This does not change the verdict.")

        st.markdown("**File details (EXIF)**")
        exif = read_exif(data)
        if exif:
            _table(exif)
        else:
            st.write("No camera or software details found. This is common and proves nothing.")

        st.markdown("**Content Credentials (C2PA)**")
        result = read_content_credentials(data, filename)
        status = result["status"]
        if status == "found":
            st.write(_VALIDATION_TEXT.get(result["validation"], f"Validation: {result['validation']}"))
            _table(
                {
                    "Made with": result["made_with"],
                    "Signed by": result["signed_by"],
                    "Signed at": result["signed_at"],
                    "Actions": result["actions"],
                    "Source type": result["source_type"],
                }
            )
        elif status == "none":
            st.write("No embedded Content Credentials. This does not show whether the image is genuine.")
        elif status == "unsupported":
            st.write("Content Credentials are not checked for this file type.")
        elif status == "not_installed":
            st.write("Install the c2pa-python package to enable this check.")
        else:
            st.warning(f"Content Credentials could not be read: {result['message']}")
