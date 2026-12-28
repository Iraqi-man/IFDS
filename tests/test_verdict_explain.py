import numpy as np

from src.ai_models.base_model import AIDetectionResult
from src.classical.base_detector import DetectionResult
from src.reporting.report_generator import ReportGenerator
from src.verdict import VerdictService
from src.verdict_explain import usage_status


def _phone_photo_results():
    """Numbers from a real phone photo that was reported as Review needed."""
    def classical(name, forged, conf, matches, keypoints, error=None):
        return DetectionResult(name, forged, conf, matches, keypoints, 0.1, error_message=error)

    def ai(name, forged, conf):
        return AIDetectionResult(name, forged, conf, "Tampered" if forged else "Authentic", 0.1)

    results = {
        "classical": {
            "SURF": classical("SURF", False, 0.0, 0, 0, "non-free"),
            "SIFT": classical("SIFT", True, 0.432, 17, 14732),
            "AKAZE": classical("AKAZE", True, 0.507, 29, 24125),
            "ORB": classical("ORB", False, 0.191, 8, 2500),
        },
        "ai": {
            "Xception": ai("Xception", False, 0.501),
            "EfficientNet CNN": ai("EfficientNet CNN", True, 0.789),
        },
        "forensics": {"ela": {"ela_flag": False, "ela_stats": {"ratio_above": 0.0, "mean": 1.32, "max": 50}}},
    }
    results["final_verdict"] = VerdictService.evaluate(results)
    return results


def test_score_and_usage_match_the_real_report():
    results = _phone_photo_results()
    verdict = results["final_verdict"]
    assert round(verdict.score, 3) == 0.421
    assert usage_status("SIFT", None, verdict) == "Ignored (below cut-off)"
    assert usage_status("Xception", None, verdict) == "Ignored (below cut-off)"
    assert usage_status("AKAZE", None, verdict) == "Counted as Tampered"
    assert usage_status("SURF", "non-free", verdict) == "Unavailable"


def test_reports_show_usage_and_unavailable():
    results = _phone_photo_results()
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    report = ReportGenerator()
    page = report.generate_html(image, {"filename": "tt.jpg"}, results)
    assert "<td>SURF</td><td>Unavailable</td>" in page
    assert "Ignored (below cut-off)" in page
    assert report.generate_pdf(image, {"filename": "tt.jpg"}, results).startswith(b"%PDF")
