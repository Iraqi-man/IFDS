"""
@file forensics_agent.py
@brief AI Forensic Analyst: turns structured IFDS + extended signals into a
       natural-language forensic summary. Uses local Ollama if available,
       otherwise falls back to a deterministic expert analyst.
"""

from __future__ import annotations

import re

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any


@dataclass
class AgentReport:
    summary: str
    explanation: list[str]
    recommendation: str
    used_llm: bool
    model_name: str = "deterministic-expert"
    raw_text: str = ""


def _collect_signals(results: dict[str, Any]) -> dict[str, Any]:
    classical = {}
    for name, res in (results.get("classical") or {}).items():
        classical[name] = {
            "verdict": "Tampered" if getattr(res, "is_forged", False) else "Authentic",
            "confidence": round(float(getattr(res, "confidence", 0.0) or 0.0), 3),
            "matches": getattr(res, "match_count", 0),
            "keypoints": getattr(res, "total_keypoints", 0),
            "error": getattr(res, "error_message", None),
        }

    ai = {}
    for name, res in (results.get("ai") or {}).items():
        if name == "Claim Photo Integrity v4":
            continue  # AI-generated screening, not tampering evidence
        ai[name] = {
            "verdict": getattr(res, "class_label", "Unknown"),
            "confidence": round(float(getattr(res, "confidence", 0.0) or 0.0), 3),
            "error": getattr(res, "error_message", None),
        }

    forensics = results.get("forensics") or {}
    ela = forensics.get("ela") if isinstance(forensics, dict) else {}
    ela_summary = None
    if isinstance(ela, dict) and "ela_stats" in ela:
        stats = ela.get("ela_stats") or {}
        ela_summary = {
            "flag": bool(ela.get("ela_flag", False)),
            "mean": round(float(stats.get("mean", 0.0)), 2),
            "max": round(float(stats.get("max", 0.0)), 2),
            "ratio_above": round(float(stats.get("ratio_above", 0.0)), 4),
            "threshold": stats.get("threshold", 50),
        }

    fv = results.get("final_verdict")
    verdict = None
    if fv is not None:
        verdict = {
            "label": getattr(fv, "label", "Unknown"),
            "level": getattr(fv, "level", "Unknown"),
            "score": round(float(getattr(fv, "score", 0.0)), 3),
            "summary": getattr(fv, "summary", ""),
        }

    pair = results.get("pair") if isinstance(results, dict) else None

    return {
        "classical": classical,
        "ai": ai,
        "ela": ela_summary,
        "verdict": verdict,
        "pair": pair,
    }


def _deterministic_report(signals: dict[str, Any]) -> AgentReport:
    lines: list[str] = []
    rec_parts: list[str] = []

    verdict = signals.get("verdict") or {}
    label = verdict.get("label", "Unknown")
    score = verdict.get("score", 0.0)
    summary = f"Overall ensemble verdict: {label} (score {score:.3f})."

    classical = signals.get("classical") or {}
    tampered_cls = [
        k for k, v in classical.items()
        if v["verdict"] == "Tampered" and v["confidence"] >= 0.45
    ]
    authentic_cls = [
        k for k, v in classical.items()
        if v["verdict"] == "Authentic" and v["confidence"] >= 0.45
    ]
    if tampered_cls:
        lines.append(
            f"Classical keypoint detectors flagged tampering in: {', '.join(tampered_cls)} "
            f"(highest confidence: {max(classical[k]['confidence'] for k in tampered_cls):.1%})."
        )
    if authentic_cls:
        prefix = "Other classical detectors" if tampered_cls else "Classical detectors"
        lines.append(f"{prefix} reported authentic: {', '.join(authentic_cls)}.")
    if not tampered_cls and not authentic_cls:
        lines.append("Classical detectors were inconclusive or unavailable.")

    ai = signals.get("ai") or {}
    ai_tampered = [
        k for k, v in ai.items()
        if str(v.get("verdict", "")).lower() in ("tampered", "forged", "fake")
    ]
    ai_authentic = [
        k for k, v in ai.items()
        if str(v.get("verdict", "")).lower() in ("authentic", "real", "original")
    ]
    if ai_tampered:
        best = max(ai[k]["confidence"] for k in ai_tampered)
        lines.append(
            f"AI models predicted tampering: {', '.join(ai_tampered)} (up to {best:.1%})."
        )
    if ai_authentic:
        lines.append(f"AI models predicted authentic: {', '.join(ai_authentic)}.")
    if not ai:
        lines.append("AI models were not run or unavailable.")

    ela = signals.get("ela")
    if ela:
        if ela["flag"]:
            lines.append(
                f"ELA shows an anomaly: mean residual {ela['mean']}, max {ela['max']}, "
                f"{ela['ratio_above']:.2%} of pixels exceed threshold {ela['threshold']}."
            )
            rec_parts.append("Inspect bright ELA regions; compression history differs there.")
        else:
            lines.append(
                f"ELA did not exceed the anomaly threshold (mean {ela['mean']}, max {ela['max']})."
            )
    else:
        lines.append("ELA was disabled or unavailable.")

    pair = signals.get("pair")
    if pair:
        if pair.get("hash_match"):
            lines.append("Pair comparison: files are byte-for-byte identical (SHA-256 match).")
        else:
            lines.append(
                "Pair comparison: SHA-256 digests differ — files are not byte-identical. "
                "This can result from edits, re-saving, metadata changes, or format conversion."
            )
        if pair.get("ela_flag_a") is not None or pair.get("ela_flag_b") is not None:
            lines.append(
                f"Pair ELA flags: A={pair.get('ela_flag_a')}, B={pair.get('ela_flag_b')}."
            )

    if "tamper" in str(label).lower():
        rec = (
            "Recommendation: treat as potentially manipulated. Review the highlighted ELA regions, "
            "compare feature matches, and verify metadata/provenance before drawing conclusions."
        )
    elif "authentic" in str(label).lower():
        rec = (
            "Recommendation: no strong tampering evidence detected by the enabled methods. "
            "This does not guarantee authenticity — keep original evidence intact."
        )
    else:
        rec = (
            "Recommendation: inconclusive. Enable more detectors or provide a reference image for pair comparison."
        )

    if rec_parts:
        rec = rec + " " + " ".join(rec_parts)

    return AgentReport(
        summary=summary,
        explanation=lines,
        recommendation=rec,
        used_llm=False,
        model_name="deterministic-expert",
    )


def check_ollama_status(
    model: str = "qwen3:1.7b",
    host: str | None = None,
    timeout: float = 1.0,
) -> dict[str, Any]:
    """Quick Ollama availability check for the UI (does not start the server)."""
    host = host or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in data.get("models", [])]
        model_available = any(
            model == m or m.startswith(model.split(":")[0]) for m in models
        )
        return {"online": True, "model_available": model_available, "models": models}
    except Exception:
        return {"online": False, "model_available": False, "models": []}


def strip_thinking(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _try_ollama(
    signals: dict[str, Any],
    model: str = "qwen3:1.7b",
) -> AgentReport | None:
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
    prompt = (
        "You are a digital image forensics analyst. Given the structured JSON signals below, "
        "write a concise, cautious forensic assessment in plain English. "
        "Do not overclaim: ELA brightness is not proof of tampering; a hash mismatch may come from re-saving. "
        "Return 3 short sections: Summary, Key Evidence, Recommendation.\n\n"
        f"Signals:\n{json.dumps(signals, indent=2)}"
    )
    payload = json.dumps(
        {"model": model, "prompt": prompt, "stream": False}
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{host}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = strip_thinking(data.get("response", "")).strip()
        if not text:
            return None
        return AgentReport(
            summary="",
            explanation=[],
            recommendation="",
            used_llm=True,
            model_name=model,
            raw_text=text,
        )
    except Exception:
        return None


def analyze_with_agent(
    results: dict[str, Any],
    prefer_llm: bool = True,
    model: str = "qwen3:1.7b",
) -> AgentReport:
    signals = _collect_signals(results)
    det = _deterministic_report(signals)
    if prefer_llm and os.environ.get("IFDS_USE_OLLAMA", "1") == "1":
        llm_report = _try_ollama(signals, model=model)
        if llm_report is not None:
            return llm_report
    return det
