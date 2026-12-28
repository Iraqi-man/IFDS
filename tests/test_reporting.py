"""Tests for IFDS Extended report generator (aligned with new ReportGenerator API)."""
from __future__ import annotations

import numpy as np

from src.ai_models.base_model import AIDetectionResult
from src.classical.base_detector import DetectionResult
from src.reporting.report_generator import ReportGenerator
from src.verdict import FinalVerdict


def _make_results():
    return {
        "classical": {
            "SIFT": DetectionResult(
                algorithm="SIFT",
                is_forged=True,
                confidence=0.82,
                match_count=18,
                total_keypoints=120,
                processing_time=0.12,
            )
        },
        "ai": {
            "Xception": AIDetectionResult(
                model_name="Xception",
                is_forged=False,
                confidence=0.66,
                class_label="Authentic",
                processing_time=0.2,
            )
        },
        "forensics": {
            "ela": {
                "ela_flag": True,
                "ela_stats": {"mean": 20.0, "max": 250.0, "ratio_above": 0.12, "threshold": 50},
            }
        },
        "processing_time": 0.4,
        "final_verdict": FinalVerdict(
            label="Tampered",
            level="High suspicion",
            score=0.9,
            tampered_score=1.0,
            authentic_score=0.1,
            summary="Strong tampering evidence.",
        ),
    }


def test_generate_html_contains_sections(sample_rgb_image) -> None:
    metadata = {
        "filename": "sample.png",
        "format": "PNG",
        "width": 256,
        "height": 256,
        "channels": 3,
        "size_mb": 0.1,
    }
    html = ReportGenerator().generate_html(sample_rgb_image, metadata, _make_results())
    assert "<html" in html.lower()
    assert "IFDS Forensic Report" in html
    assert "sample.png" in html
    assert "Overall Verdict" in html
    assert "Classical Detector Results" in html
    assert "AI Model Results" in html
    assert "ELA" in html
    assert "AI Forensic Analyst" in html


def test_generate_pdf_valid_bytes(sample_rgb_image) -> None:
    metadata = {
        "filename": "sample.png",
        "format": "PNG",
        "width": 256,
        "height": 256,
        "channels": 3,
        "size_mb": 0.1,
    }
    pdf_bytes = ReportGenerator().generate_pdf(sample_rgb_image, metadata, _make_results())
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000


def test_generate_pdf_empty_results(sample_rgb_image) -> None:
    metadata = {"filename": "empty.png", "format": "PNG"}
    results = {
        "classical": {},
        "ai": {},
        "forensics": {},
        "final_verdict": FinalVerdict(
            label="Review needed",
            level="Insufficient decisive evidence",
            score=0.0,
            tampered_score=0.0,
            authentic_score=0.0,
            summary="No usable result.",
        ),
    }
    pdf_bytes = ReportGenerator().generate_pdf(sample_rgb_image, metadata, results)
    assert pdf_bytes.startswith(b"%PDF")
