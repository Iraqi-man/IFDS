"""ELA, histogram, and Sobel feature extraction (Demo1.pdf pipeline)."""
from pathlib import Path
import tempfile
from typing import Any

import cv2
import numpy as np
from PIL import Image


def compute_ela_array(image_rgb: np.ndarray, quality: int = 90, scale: int = 10) -> np.ndarray:
    """Re-save an RGB array as JPEG @ quality, return |original - recompressed| * scale."""
    original = Image.fromarray(image_rgb)

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        original.save(tmp_path, "JPEG", quality=quality)
        recompressed = Image.open(tmp_path).convert("RGB")

        a = np.asarray(original, dtype=np.int16)
        b = np.asarray(recompressed, dtype=np.int16)

        ela = np.clip(np.abs(a - b) * scale, 0, 255).astype(np.uint8)
        return ela
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def compute_ela(image_path: str, quality: int = 90, scale: int = 10) -> np.ndarray:
    """Path-based helper (kept for backward compatibility)."""
    img = Image.open(image_path).convert("RGB")
    return compute_ela_array(np.asarray(img), quality=quality, scale=scale)


def detect_ela_anomaly(ela: np.ndarray, threshold: int = 50) -> bool:
    """Return True if at least 0.2% of ELA channel values exceed threshold.

    A single bright pixel is not sufficient; this reduces false positives
    from compression noise and sharp edges on authentic photos.
    """
    flat = ela.astype(np.float32).ravel()
    if flat.size == 0:
        return False
    ratio_above = float(np.mean(flat > threshold))
    return ratio_above >= 0.002


def ela_stats(ela: np.ndarray, threshold: int = 50) -> dict[str, float]:
    """Continuous ELA summary used by the weighted verdict and UI cards."""
    flat = ela.astype(np.float32).ravel()
    total = max(1, flat.size)
    above = float(np.sum(flat > threshold))
    return {
        "mean": float(flat.mean()),
        "max": float(flat.max()),
        "p95": float(np.percentile(flat, 95)),
        "ratio_above": above / total,
        "threshold": float(threshold),
    }


def compute_color_histogram(img_rgb: np.ndarray) -> np.ndarray:
    """Three-channel histogram, 16 bins per channel."""
    return cv2.calcHist(
        [img_rgb], [0, 1, 2], None,
        [16, 16, 16], [0, 256, 0, 256, 0, 256],
    )


def compute_sobel_map(img_rgb: np.ndarray) -> np.ndarray:
    """Grayscale Sobel edge-magnitude map, normalized to 0–255."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def analyze_array(
    image_rgb: np.ndarray,
    ela_threshold: int = 50,
    jpeg_quality: int = 90,
    ela_scale: int = 10,
) -> dict[str, Any]:
    """Return all Demo1 signals for an RGB uint8 image array."""
    ela = compute_ela_array(image_rgb, quality=jpeg_quality, scale=ela_scale)
    return {
        "ela": ela,  # RGB uint8
        "ela_flag": detect_ela_anomaly(ela, threshold=ela_threshold),
        "ela_stats": ela_stats(ela, threshold=ela_threshold),
        "sobel": compute_sobel_map(image_rgb),
        "histogram": compute_color_histogram(image_rgb),
        "jpeg_quality": jpeg_quality,
        "ela_scale": ela_scale,
        "ela_threshold": ela_threshold,
    }


def analyze_single_image(image_path: str, ela_threshold: int = 50) -> dict[str, Any]:
    """Path-based convenience wrapper (used in bash tests / pair mode)."""
    img_rgb = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    out = analyze_array(img_rgb, ela_threshold=ela_threshold)
    out["image_path"] = image_path
    out["shape"] = img_rgb.shape
    return out
