"""Tests for optional Claim Photo Integrity v4 wrapper."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ai_models.claim_photo_integrity_model import ClaimPhotoIntegrityModel


def _fake_image():
    return np.zeros((64, 64, 3), dtype=np.uint8)


def test_unavailable_result_shape():
    res = ClaimPhotoIntegrityModel.unavailable_result("no weights")
    assert res.model_name == "Claim Photo Integrity v4"
    assert res.class_label == "Unavailable"
    assert res.confidence == 0.0
    assert res.error_message == "no weights"


def test_predict_real_label():
    m = ClaimPhotoIntegrityModel()
    m.pipe = lambda img: [
        {"label": "real", "score": 0.91},
        {"label": "ai_generated", "score": 0.09},
    ]
    res = m.predict(_fake_image())
    assert res.class_label == "real"
    assert res.confidence == 0.91
    assert res.is_forged is False


def test_predict_ai_generated_label():
    m = ClaimPhotoIntegrityModel()
    m.pipe = lambda img: [
        {"label": "ai_generated", "score": 0.97},
        {"label": "real", "score": 0.03},
    ]
    res = m.predict(_fake_image())
    assert res.class_label == "ai_generated"
    assert res.is_forged is True
    assert res.confidence == 0.97


def test_claim_photo_excluded_from_verdict():
    from src.ai_models.base_model import AIDetectionResult
    from src.verdict import VerdictService

    claim = AIDetectionResult(
        model_name="Claim Photo Integrity v4",
        is_forged=True,
        confidence=0.99,
        class_label="ai_generated",
        processing_time=0.1,
    )
    results = {"classical": {}, "ai": {"Claim Photo Integrity v4": claim}, "forensics": {}}
    verdict = VerdictService.evaluate(results)
    assert not any(s.name == "Claim Photo Integrity v4" for s in verdict.signals)
    assert verdict.tampered_score == 0.0
