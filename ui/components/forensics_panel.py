"""Streamlit UI components for extended forensics (ELA, Sobel, Histogram, Pair Comparison)."""
from __future__ import annotations

import html
import json
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st

from src.classical.ela_detector import analyze_single_image
from src.pair_forensics import build_pair_report, pixel_difference


def _to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img


def _metric_cards(items: list[tuple[str, str, bool]]) -> None:
    """Render IFDS-style metric cards: (label, value, is_warning)."""
    cards = []
    for label, value, warn in items:
        cls = "is-danger" if warn else "is-success"
        cards.append(
            f"<div class='ifds-result-card {cls}' style='padding:0.75rem 1rem;'>"
            f"<div class='ifds-card-topline'><span>{html.escape(label)}</span></div>"
            f"<div class='ifds-card-verdict' style='font-size:1.25rem;'>{html.escape(value)}</div>"
            f"</div>"
        )
    st.markdown(
        f"<div style='display:grid;grid-template-columns:repeat(4,1fr);gap:0.75rem;margin:0.5rem 0 1rem 0;'>"
        f"{''.join(cards)}</div>",
        unsafe_allow_html=True,
    )


def render_forensics_panel(
    results: dict[str, Any],
    image_rgb: np.ndarray | None = None,
    image_a_path: str | None = None,
    image_a_name: str = "image",
    ela_threshold: int = 50,
    jpeg_quality: int = 90,
) -> dict[str, Any] | None:
    pair_report: dict[str, Any] | None = None

    forensics = results.get("forensics", {}) or {}
    ela_data = forensics.get("ela", {}) if isinstance(forensics, dict) else {}
    sobel = forensics.get("sobel")
    hist = forensics.get("histogram")

    tab_ela, tab_pair = st.tabs(["ELA / Sobel / Histogram", "Pair Comparison"])

    with tab_ela:
        if not ela_data and sobel is None:
            st.info("ELA / Sobel / Histogram were not enabled or could not be computed.")
        else:
            if ela_data:
                ela_img = ela_data.get("ela")
                ela_flag = bool(ela_data.get("ela_flag", False))
                stats = ela_data.get("ela_stats", {}) or {}

                _metric_cards(
                    [
                        ("ELA Flag", "ANOMALY" if ela_flag else "OK", ela_flag),
                        ("ELA Mean", f"{stats.get('mean', 0.0):.2f}", False),
                        ("ELA Max", f"{stats.get('max', 0.0):.0f}", False),
                        (
                            f"Ratio > {int(stats.get('threshold', ela_threshold))}",
                            f"{stats.get('ratio_above', 0.0):.2%}",
                            False,
                        ),
                    ]
                )

                col1, col2 = st.columns(2)
                with col1:
                    if image_rgb is not None:
                        st.image(
                            _to_rgb(image_rgb),
                            caption="Original image",
                            use_column_width=True,
                        )
                with col2:
                    if ela_img is not None:
                        st.image(
                            _to_rgb(ela_img),
                            caption=f"ELA (Q={jpeg_quality}, ×10 amplified)",
                            use_column_width=True,
                        )

                st.caption(
                    "ELA highlights regions whose compression history differs. "
                    "A bright area is a signal to inspect, not proof of tampering."
                )

            st.divider()
            col_s, col_h = st.columns(2)
            with col_s:
                st.subheader("Sobel edge map")
                if sobel is not None:
                    st.image(
                        cv2.cvtColor(sobel, cv2.COLOR_GRAY2RGB)
                        if sobel.ndim == 2
                        else sobel,
                        caption="Grayscale Sobel magnitude",
                        use_column_width=True,
                    )
                else:
                    st.caption("Sobel edge map not available.")
            with col_h:
                st.subheader("Color histogram (marginal)")
                if hist is not None and getattr(hist, "ndim", 0) == 3:
                    r = hist.sum(axis=(1, 2))
                    g = hist.sum(axis=(0, 2))
                    b = hist.sum(axis=(0, 1))
                    bins = list(range(16))
                    st.line_chart(
                        {
                            "bin": bins,
                            "R": r.tolist(),
                            "G": g.tolist(),
                            "B": b.tolist(),
                        },
                        x="bin",
                        y=["R", "G", "B"],
                    )
                    st.caption("16 bins per channel, summed over the other two channels.")
                else:
                    st.caption("Histogram not available.")

    with tab_pair:
        st.subheader("Reference A vs Comparison B")
        if image_a_path is None:
            st.warning("Reference image path is not available for pair comparison.")
            return pair_report

        file_b = st.file_uploader(
            "Upload comparison image B",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            key="pair_file_b",
        )
        if not file_b:
            st.caption("Upload a second image to compute SHA-256, ELA flags, and pixel diff.")
            return pair_report

        suffix = Path(file_b.name).suffix or ".jpg"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(file_b.getbuffer())
            path_b = tmp.name

        try:
            res_b = analyze_single_image(path_b, ela_threshold=ela_threshold)
            rep = build_pair_report(
                image_a_path,
                path_b,
                ela_flag_a=ela_data.get("ela_flag") if isinstance(ela_data, dict) else None,
                ela_flag_b=res_b.get("ela_flag"),
                ela_threshold=ela_threshold,
                jpeg_quality=jpeg_quality,
            )
            pair_report = rep

            _metric_cards(
                [
                    ("SHA-256 Match", "YES" if rep["hash_match"] else "NO", not rep["hash_match"]),
                    (
                        "Dimensions Match",
                        "YES" if rep["pixel_difference_ok"] else "NO",
                        not rep["pixel_difference_ok"],
                    ),
                    (
                        "ELA Flag A",
                        "ANOMALY" if rep.get("ela_flag_a") else "OK",
                        bool(rep.get("ela_flag_a")),
                    ),
                    (
                        "ELA Flag B",
                        "ANOMALY" if rep.get("ela_flag_b") else "OK",
                        bool(rep.get("ela_flag_b")),
                    ),
                ]
            )

            st.code(f"A: {rep['sha256_a']}\nB: {rep['sha256_b']}", language="text")

            if rep["hash_match"]:
                st.success("Files are byte-for-byte identical.")
            else:
                st.warning(
                    "Hashes differ. Note: re-saving, metadata edits, or format conversion "
                    "also change the hash — this alone is not proof of tampering."
                )

            diff, diff_err = pixel_difference(image_a_path, path_b)
            if diff_err:
                st.error(diff_err)
            elif diff is not None:
                st.image(
                    cv2.cvtColor(diff, cv2.COLOR_BGR2RGB),
                    caption="|A − B| pixel difference",
                    use_column_width=True,
                )

            st.divider()
            st.subheader("ELA comparison")
            c1, c2 = st.columns(2)
            with c1:
                if isinstance(ela_data, dict) and ela_data.get("ela") is not None:
                    st.image(
                        _to_rgb(ela_data["ela"]),
                        caption=f"ELA A (flag={rep.get('ela_flag_a')})",
                        use_column_width=True,
                    )
            with c2:
                if res_b.get("ela") is not None:
                    st.image(
                        _to_rgb(res_b["ela"]),
                        caption=f"ELA B (flag={rep.get('ela_flag_b')})",
                        use_column_width=True,
                    )

            report_txt = "\n".join(f"{k}: {v}" for k, v in rep.items()) + "\n"
            d1, d2 = st.columns(2)
            with d1:
                st.download_button(
                    "Download pair report (JSON)",
                    data=json.dumps(rep, indent=2),
                    file_name="ifds_pair_report.json",
                    mime="application/json",
                    use_container_width=True,
                )
            with d2:
                st.download_button(
                    "Download pair report (TXT)",
                    data=report_txt,
                    file_name="ifds_pair_report.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
        finally:
            Path(path_b).unlink(missing_ok=True)

    return pair_report
