"""
@file analysis_service.py
@brief Orchestrates classical, AI, and extended forensics analysis without letting one failure stop the run.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.ai_models.base_model import AIDetectionResult
from src.ai_models.efficientnet_model import EfficientNetForensicModel
from src.ai_models.gradcam import GradCAM
from src.ai_models.xception_model import XceptionForensicModel
from src.ai_models.claim_photo_integrity_model import ClaimPhotoIntegrityModel
from src.classical.akaze_detector import AKAZEDetector
from src.classical.base_detector import BaseDetector, DetectionResult
from src.classical.ela_detector import analyze_array
from src.classical.orb_detector import ORBDetector
from src.classical.sift_detector import SIFTDetector
from src.classical.surf_detector import SURFDetector
from src.preprocessing.image_loader import ImageLoader


@dataclass
class AnalysisSelection:
    """User-selected algorithms for one analysis run."""

    run_sift: bool = True
    run_surf: bool = True
    run_akaze: bool = True
    run_orb: bool = True
    run_xception: bool = True
    run_efficientnet: bool = True
    run_gradcam: bool = True
    # extended forensics additions
    run_ela: bool = True
    run_sobel_hist: bool = True
    run_claim_photo: bool = False


@dataclass
class AnalysisBundle:
    """Aggregated outputs from classical, AI, and forensics analysis."""

    classical: dict[str, DetectionResult] = field(default_factory=dict)
    ai: dict[str, AIDetectionResult] = field(default_factory=dict)
    forensics: dict[str, Any] = field(default_factory=dict)
    processing_time: float = 0.0


class AnalysisService:
    """Runs selected IFDS detectors, AI models, and extended forensics for a single image."""

    def __init__(
        self,
        xception_model: XceptionForensicModel | None = None,
        efficientnet_model: EfficientNetForensicModel | None = None,
        claim_photo_model: ClaimPhotoIntegrityModel | None = None,
    ) -> None:
        self.xception_model = xception_model
        self.efficientnet_model = efficientnet_model
        self.claim_photo_model = claim_photo_model

    def run(self, image: np.ndarray, selection: AnalysisSelection) -> AnalysisBundle:
        start = time.perf_counter()
        bundle = AnalysisBundle()
        bundle.classical = self.run_classical(image, selection)
        bundle.ai = self.run_ai(image, selection)
        if selection.run_ela or selection.run_sobel_hist:
            bundle.forensics = self.run_forensics(image, selection)
        bundle.processing_time = time.perf_counter() - start
        return bundle

    def run_classical(
        self,
        image: np.ndarray,
        selection: AnalysisSelection,
    ) -> dict[str, DetectionResult]:
        detectors: list[BaseDetector] = []
        results: dict[str, DetectionResult] = {}

        for enabled, factory, name in (
            (selection.run_sift, SIFTDetector, "SIFT"),
            (selection.run_surf, SURFDetector, "SURF"),
            (selection.run_akaze, AKAZEDetector, "AKAZE"),
            (selection.run_orb, ORBDetector, "ORB"),
        ):
            if not enabled:
                continue
            try:
                detectors.append(factory())
            except Exception as exc:
                results[name] = DetectionResult(
                    algorithm=name,
                    is_forged=False,
                    confidence=0.0,
                    match_count=0,
                    total_keypoints=0,
                    processing_time=0.0,
                    error_message=str(exc),
                )

        for detector in detectors:
            name = detector.get_name()
            try:
                results[name] = detector.detect(image)
            except Exception as exc:
                results[name] = DetectionResult(
                    algorithm=name,
                    is_forged=False,
                    confidence=0.0,
                    match_count=0,
                    total_keypoints=0,
                    processing_time=0.0,
                    error_message=str(exc),
                )
        return results

    def run_ai(
        self,
        image: np.ndarray,
        selection: AnalysisSelection,
    ) -> dict[str, AIDetectionResult]:
        results: dict[str, AIDetectionResult] = {}

        if selection.run_xception:
            xception = self.xception_model or XceptionForensicModel()
            try:
                if xception.model is None:
                    xception.load_weights()
                xception_input = ImageLoader.preprocess_for_xception(image)
                result = xception.predict(xception_input)
                if selection.run_gradcam and xception.model is not None:
                    try:
                        heatmap, overlay = GradCAM(xception.model).generate(
                            np.expand_dims(xception_input, axis=0)
                        )
                        result.heatmap = heatmap
                        result.overlay_image = overlay
                    except Exception as exc:
                        result.error_message = (
                            f"Grad-CAM could not be generated: {self._short_error(exc)}"
                        )
                results["Xception"] = result
            except Exception as exc:
                results["Xception"] = XceptionForensicModel.unavailable_result(str(exc))

        if selection.run_efficientnet:
            efficientnet = self.efficientnet_model or EfficientNetForensicModel()
            try:
                if efficientnet.model is None:
                    efficientnet.load_weights()
                efficientnet_input = ImageLoader.preprocess_for_efficientnet(image)
                results["EfficientNet CNN"] = efficientnet.predict(efficientnet_input)
            except Exception as exc:
                results["EfficientNet CNN"] = EfficientNetForensicModel.unavailable_result(
                    str(exc)
                )

        if selection.run_claim_photo:
            claim_photo = self.claim_photo_model or ClaimPhotoIntegrityModel()
            try:
                if claim_photo.pipe is None:
                    claim_photo.load_weights()
                results["Claim Photo Integrity v4"] = claim_photo.predict(image)
            except Exception as exc:
                results["Claim Photo Integrity v4"] = ClaimPhotoIntegrityModel.unavailable_result(
                    str(exc)
                )

        return results

    def run_forensics(self, image: np.ndarray, selection: AnalysisSelection) -> dict[str, Any]:
        """Compute extended forensics features (ELA, ELA stats, Sobel, histogram)."""
        out: dict[str, Any] = {}
        try:
            if selection.run_ela:
                # analyze_array computes ELA + stats (and sobel/hist if enabled)
                ela_out = analyze_array(image)
                out["ela"] = {
                    "ela": ela_out["ela"],
                    "ela_flag": ela_out["ela_flag"],
                    "ela_stats": ela_out["ela_stats"],
                    "threshold": ela_out["ela_threshold"],
                }
            if selection.run_sobel_hist:
                from src.classical.ela_detector import compute_sobel_map, compute_color_histogram

                out["sobel"] = compute_sobel_map(image)
                out["histogram"] = compute_color_histogram(image)
        except Exception as exc:
            out["error"] = self._short_error(exc)
        return out

    @staticmethod
    def _short_error(exc: Exception, max_length: int = 240) -> str:
        message = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
        return message[:max_length]

    @staticmethod
    def to_dict(bundle: AnalysisBundle) -> dict[str, Any]:
        return {
            "classical": bundle.classical,
            "ai": bundle.ai,
            "forensics": bundle.forensics,
            "processing_time": bundle.processing_time,
        }
