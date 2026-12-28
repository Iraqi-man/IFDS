"""Optional dependency guards for lean test runs."""
import pytest

def test_claim_photo_optional_imports():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.ai_models.claim_photo_integrity_model import ClaimPhotoIntegrityModel
    assert ClaimPhotoIntegrityModel is not None
