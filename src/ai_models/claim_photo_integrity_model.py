"""Optional Claim Photo Integrity v4 classifier (real vs AI-generated).

This is an AI-generated image triage classifier, NOT a tamper detector.
It is intentionally excluded from VerdictService so it never affects the
tampering ensemble score. Use it only as an informational AI card.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from PIL import Image

from config.settings import CLAIM_PHOTO_INTEGRITY_MODEL_ID
from src.ai_models.base_model import AIDetectionResult


AI_GENERATED_LABELS = {
    "ai_generated", "ai-generated", "ai generated",
    "fake", "artificial", "ai",
}


class ClaimPhotoIntegrityModel:
    """Whole-image AI-generated screening classifier."""

    def __init__(self, model_id: str = CLAIM_PHOTO_INTEGRITY_MODEL_ID) -> None:
        self.model_id = model_id
        self.pipe: Any | None = None

    def load_weights(self) -> None:
        """Load the Hugging Face pipeline (CPU). Raises ImportError if transformers missing."""
        from transformers import pipeline
        self.pipe = pipeline(
            "image-classification",
            model=self.model_id,
            device=-1,
        )

    def predict(self, image_rgb: np.ndarray) -> AIDetectionResult:
        if self.pipe is None:
            raise RuntimeError("Claim Photo model is not loaded. Call load_weights() first.")
        start = time.perf_counter()
        pil_image = Image.fromarray(image_rgb.astype(np.uint8))
        raw = self.pipe(pil_image)
        if not raw:
            raise RuntimeError("Claim Photo pipeline returned no predictions.")
        top = max(raw, key=lambda item: float(item["score"]))
        label = str(top["label"])
        score = float(top["score"])
        is_ai_generated = label.strip().lower() in AI_GENERATED_LABELS
        return AIDetectionResult(
            model_name="Claim Photo Integrity v4",
            is_forged=is_ai_generated,
            confidence=score,
            class_label=label,
            processing_time=time.perf_counter() - start,
        )

    @staticmethod
    def unavailable_result(message: str) -> AIDetectionResult:
        return AIDetectionResult(
            model_name="Claim Photo Integrity v4",
            is_forged=False,
            confidence=0.0,
            class_label="Unavailable",
            processing_time=0.0,
            error_message=message,
        )
