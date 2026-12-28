"""Offline provenance checks: EXIF details and Content Credentials (C2PA).

Information only. These results are deliberately not used by VerdictService.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

C2PA_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}

_EXIF_FIELDS = ("Make", "Model", "Software", "DateTime", "DateTimeOriginal")
_EXIF_SUB_IFD = 0x8769
_GPS_IFD = 0x8825


def read_exif(data: bytes) -> dict[str, str]:
    """Return selected EXIF fields. Empty if the file has none or cannot be read."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            exif = image.getexif()
            tags = dict(exif)
            tags.update(exif.get_ifd(_EXIF_SUB_IFD))
            has_gps = bool(exif.get_ifd(_GPS_IFD))
    except Exception:
        return {}

    found: dict[str, str] = {}
    for tag_id, value in tags.items():
        name = ExifTags.TAGS.get(tag_id)
        if name in _EXIF_FIELDS:
            text = str(value).strip("\x00 ")
            if text:
                found[name] = text
    if has_gps:
        found["Location data"] = "Present (coordinates not shown)"
    return found


def read_content_credentials(data: bytes, filename: str) -> dict[str, Any]:
    """Read a C2PA manifest embedded in the file, without any network request.

    status is one of: found, none, unsupported, not_installed, error.
    """
    mime = C2PA_MIME.get(Path(filename).suffix.lower())
    if mime is None:
        return {"status": "unsupported"}
    try:
        import c2pa
    except ImportError:
        return {"status": "not_installed"}

    try:
        settings = c2pa.Settings.from_dict({"verify": {"remote_manifest_fetch": False}})
        with c2pa.Context(settings) as context:
            with c2pa.Reader(mime, io.BytesIO(data), context=context) as reader:
                store = json.loads(reader.json())
        manifest = store["manifests"][store["active_manifest"]]
    except Exception as exc:
        if "ManifestNotFound" in f"{type(exc).__name__} {exc}":
            return {"status": "none"}
        return {"status": "error", "message": str(exc)[:200]}

    signature = manifest.get("signature_info") or {}
    tools = [t.get("name") for t in manifest.get("claim_generator_info") or [] if t.get("name")]
    actions: list[str] = []
    source_types: list[str] = []
    for assertion in manifest.get("assertions", []):
        if str(assertion.get("label", "")).startswith("c2pa.actions"):
            for action in (assertion.get("data") or {}).get("actions", []):
                if action.get("action"):
                    actions.append(action["action"])
                if action.get("digitalSourceType"):
                    source_types.append(action["digitalSourceType"].rsplit("/", 1)[-1])

    return {
        "status": "found",
        "validation": store.get("validation_state", "Unknown"),
        "made_with": ", ".join(tools) or manifest.get("claim_generator") or "Not stated",
        "signed_by": signature.get("issuer") or "Not stated",
        "signed_at": signature.get("time") or "Not stated",
        "actions": ", ".join(dict.fromkeys(actions)) or "Not stated",
        "source_type": ", ".join(dict.fromkeys(source_types)) or "Not stated",
    }
