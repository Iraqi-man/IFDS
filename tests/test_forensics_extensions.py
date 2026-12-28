"""Tests for IFDS Extended modules: ELA, pair forensics, AI agent, report generator."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.forensics_agent import analyze_with_agent
from src.classical.ela_detector import analyze_array, ela_stats, detect_ela_anomaly
from src.pair_forensics import build_pair_report, pixel_difference, sha256_file
from src.reporting.report_generator import ReportGenerator


def _synthetic_image(h: int = 120, w: int = 160) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[: h // 2, :, :] = (120, 180, 240)
    img[h // 2 :, :, :] = (40, 90, 60)
    cv2.rectangle(img, (20, 20), (60, 60), (255, 0, 255), -1)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _write_tmp_jpg(tmp_path: Path, name: str, img_rgb: np.ndarray) -> str:
    p = tmp_path / name
    cv2.imwrite(str(p), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    return str(p)


def test_ela_detector_analyze_array():
    img = _synthetic_image()
    out = analyze_array(img, ela_threshold=50, jpeg_quality=90, ela_scale=10)
    assert out["ela"].shape == img.shape
    assert isinstance(out["ela_flag"], bool)
    assert out["sobel"].shape == img.shape[:2]
    assert out["histogram"].shape == (16, 16, 16)
    stats = out["ela_stats"]
    assert set(stats.keys()) >= {"mean", "max", "p95", "ratio_above", "threshold"}
    assert stats["threshold"] == 50.0


def test_ela_detector_helpers():
    img = _synthetic_image()
    out = analyze_array(img)
    flag = detect_ela_anomaly(out["ela"], threshold=50)
    stats = ela_stats(out["ela"], threshold=50)
    assert isinstance(flag, bool)
    assert isinstance(stats["mean"], float)
    assert 0.0 <= stats["ratio_above"] <= 1.0


def test_pair_forensics(tmp_path):
    img_a = _synthetic_image()
    img_b = img_a.copy()
    img_b[20:60, 20:60] = (0, 255, 0)

    path_a = _write_tmp_jpg(tmp_path, "a.jpg", img_a)
    path_b = _write_tmp_jpg(tmp_path, "b.jpg", img_b)

    assert sha256_file(path_a) == sha256_file(path_a)
    assert sha256_file(path_a) != sha256_file(path_b)

    diff, err = pixel_difference(path_a, path_b)
    assert err is None
    assert diff is not None and diff.shape[:2] == img_a.shape[:2]

    smaller = img_a[:60, :80]
    path_small = _write_tmp_jpg(tmp_path, "small.jpg", smaller)
    diff2, err2 = pixel_difference(path_a, path_small)
    assert diff2 is None and err2 and "Shape mismatch" in err2

    rep = build_pair_report(path_a, path_b, ela_flag_a=False, ela_flag_b=True)
    assert rep["hash_match"] is False
    assert rep["pixel_difference_ok"] is True
    assert rep["sha256_a"] != rep["sha256_b"]


def test_forensics_agent_deterministic():
    class _Dummy:
        pass

    dummy_cls = _Dummy()
    dummy_cls.is_forged = True
    dummy_cls.confidence = 0.9
    dummy_cls.match_count = 12
    dummy_cls.total_keypoints = 100
    dummy_cls.error_message = None

    results = {
        "classical": {"SIFT": dummy_cls},
        "ai": {},
        "forensics": {
            "ela": {
                "ela_flag": True,
                "ela_stats": {"mean": 20.0, "max": 250.0, "ratio_above": 0.12, "threshold": 50},
            }
        },
        "final_verdict": None,
    }

    report = analyze_with_agent(results, prefer_llm=False)
    assert report.used_llm is False
    assert isinstance(report.explanation, list) and len(report.explanation) >= 1
    assert isinstance(report.recommendation, str) and report.recommendation


def test_report_generator_html_and_pdf():
    img = _synthetic_image()
    metadata = {
        "filename": "demo.jpg",
        "format": "JPG",
        "size_mb": 0.05,
        "width": img.shape[1],
        "height": img.shape[0],
        "channels": 3,
    }
    results = {
        "classical": {},
        "ai": {},
        "forensics": {},
        "final_verdict": None,
    }
    rg = ReportGenerator()
    html_text = rg.generate_html(img, metadata, results)
    assert "<html" in html_text.lower()
    assert "IFDS Forensic Report" in html_text

    pdf_bytes = rg.generate_pdf(img, metadata, results)
    assert isinstance(pdf_bytes, (bytes, bytearray))
    assert len(pdf_bytes) > 500
    assert pdf_bytes[:4] == b"%PDF"
