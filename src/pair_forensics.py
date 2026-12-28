"""SHA-256 hashing, pixel-wise difference, and JSON/TXT report (Demo1.pdf)."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def sha256_file(image_path: str) -> str:
    """Fixed-length SHA-256 hex fingerprint of the file bytes."""
    h = hashlib.sha256()
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_difference(path_a: str, path_b: str) -> tuple[np.ndarray | None, str | None]:
    """Absolute pixel difference. Returns (diff_bgr, error_message_or_None)."""
    a = cv2.imread(path_a)
    b = cv2.imread(path_b)

    if a is None or b is None:
        return None, "Could not read one of the images."

    if a.shape != b.shape:
        return None, f"Shape mismatch: A={a.shape} vs B={b.shape}. Resize/align first."

    return cv2.absdiff(a, b), None


def build_pair_report(
    path_a: str,
    path_b: str,
    *,
    ela_flag_a: bool | None = None,
    ela_flag_b: bool | None = None,
    ela_threshold: int = 50,
    jpeg_quality: int = 90,
) -> dict:
    """Structured JSON-serializable report for the pair comparison."""
    hash_a = sha256_file(path_a)
    hash_b = sha256_file(path_b)
    diff, diff_error = pixel_difference(path_a, path_b)

    return {
        "reference_image": path_a,
        "comparison_image": path_b,
        "sha256_a": hash_a,
        "sha256_b": hash_b,
        "hash_match": hash_a == hash_b,
        "ela_flag_a": ela_flag_a,
        "ela_flag_b": ela_flag_b,
        "ela_threshold": ela_threshold,
        "jpeg_quality": jpeg_quality,
        "pixel_difference_ok": diff_error is None,
        "pixel_difference_error": diff_error,
    }


def save_report(report: dict, json_path: str, txt_path: str | None = None) -> None:
    """Write the report to JSON and optionally to a human-readable TXT."""
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if txt_path:
        lines = []
        for k, v in report.items():
            lines.append(f"{k}: {v}")
        Path(txt_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
