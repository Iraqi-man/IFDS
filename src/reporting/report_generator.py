"""
@file report_generator.py
@brief PDF/HTML report generator for IFDS Extended.
       Includes metadata, verdict, classical/AI results, ELA stats,
       and AI Forensic Analyst summary.
"""

from __future__ import annotations
from pathlib import Path

import base64
import html
import io
from typing import Any

import cv2
import numpy as np
from PIL import Image

try:
    from fpdf import FPDF
except Exception:  # pragma: no cover
    FPDF = None  # type: ignore

from src.agent.forensics_agent import analyze_with_agent
from src.verdict_explain import score_line, usage_status


def _safe_text(value: Any) -> str:
    text = str(value if value is not None else "")
    return text.encode("latin-1", "replace").decode("latin-1")


def _numpy_rgb_to_png_bytes(img_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return buf.getvalue()


def _numpy_rgb_to_base64(img_rgb: np.ndarray) -> str:
    return base64.b64encode(_numpy_rgb_to_png_bytes(img_rgb)).decode("ascii")


class ReportGenerator:
    """Generate PDF and HTML forensic reports."""

    def _extract_sections(self, metadata: dict[str, Any], results: dict[str, Any]) -> dict[str, Any]:
        verdict = results.get("final_verdict")
        verdict_data = {}
        if verdict is not None:
            verdict_data = {
                "label": getattr(verdict, "label", "Unknown"),
                "level": getattr(verdict, "level", "Unknown"),
                "score": float(getattr(verdict, "score", 0.0)),
                "summary": getattr(verdict, "summary", ""),
                "breakdown": score_line(verdict),
                "ela_used": usage_status("ELA", None, verdict),
                "signals": [
                    {
                        "name": getattr(s, "name", ""),
                        "source_type": getattr(s, "source_type", ""),
                        "verdict": getattr(s, "verdict", ""),
                        "confidence": float(getattr(s, "confidence", 0.0)),
                        "contribution": float(getattr(s, "contribution", 0.0)),
                        "note": getattr(s, "note", ""),
                    }
                    for s in getattr(verdict, "signals", []) or []
                ],
            }

        classical = []
        for name, res in (results.get("classical") or {}).items():
            classical.append(
                {
                    "name": name,
                    "is_forged": bool(getattr(res, "is_forged", False)),
                    "confidence": float(getattr(res, "confidence", 0.0) or 0.0),
                    "matches": int(getattr(res, "match_count", 0) or 0),
                    "keypoints": int(getattr(res, "total_keypoints", 0) or 0),
                    "error": getattr(res, "error_message", None),
                    "used": usage_status(name, getattr(res, "error_message", None), verdict),
                }
            )

        ai = []
        for name, res in (results.get("ai") or {}).items():
            ai.append(
                {
                    "name": getattr(res, "model_name", name),
                    "label": getattr(res, "class_label", "Unknown"),
                    "confidence": float(getattr(res, "confidence", 0.0) or 0.0),
                    "error": getattr(res, "error_message", None),
                    "used": usage_status(
                        getattr(res, "model_name", name), getattr(res, "error_message", None), verdict
                    ),
                }
            )

        forensics = results.get("forensics") or {}
        ela = forensics.get("ela") if isinstance(forensics, dict) else {}
        ela_data = None
        if isinstance(ela, dict) and "ela_stats" in ela:
            stats = ela.get("ela_stats") or {}
            ela_data = {
                "flag": bool(ela.get("ela_flag", False)),
                "mean": float(stats.get("mean", 0.0)),
                "max": float(stats.get("max", 0.0)),
                "ratio_above": float(stats.get("ratio_above", 0.0)),
                "threshold": float(stats.get("threshold", 50)),
            }

        try:
            agent = analyze_with_agent(results, prefer_llm=False)
            agent_data = {
                "summary": agent.summary,
                "explanation": list(agent.explanation),
                "recommendation": agent.recommendation,
                "model_name": agent.model_name,
            }
        except Exception as exc:
            agent_data = {
                "summary": f"AI Analyst unavailable: {exc}",
                "explanation": [],
                "recommendation": "",
                "model_name": "unavailable",
            }

        return {
            "metadata": metadata,
            "verdict": verdict_data,
            "classical": classical,
            "ai": ai,
            "ela": ela_data,
            "agent": agent_data,
        }

    def generate_html(
        self,
        image: np.ndarray,
        metadata: dict[str, Any],
        results: dict[str, Any],
    ) -> str:
        sections = self._extract_sections(metadata, results)

        img_b64 = ""
        try:
            img_b64 = _numpy_rgb_to_base64(image)
        except Exception:
            pass

        rows_html = []
        for c in sections["classical"]:
            rows_html.append(
                f"<tr><td>{html.escape(c['name'])}</td>"
                f"<td>{'Unavailable' if c['error'] else 'Tampered' if c['is_forged'] else 'Authentic'}</td>"
                f"<td>{c['confidence']*100:.1f}%</td>"
                f"<td>{c['matches']}</td><td>{c['keypoints']}</td><td>{html.escape(c['used'])}</td></tr>"
            )
        classical_table = (
            "<table><thead><tr><th>Algorithm</th><th>Verdict</th>"
            "<th>Confidence</th><th>Matches</th><th>Keypoints</th><th>In verdict</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
            if rows_html
            else "<p>No classical results.</p>"
        )

        ai_rows = []
        for a in sections["ai"]:
            ai_rows.append(
                f"<tr><td>{html.escape(str(a['name']))}</td>"
                f"<td>{html.escape(str(a['label']))}</td>"
                f"<td>{a['confidence']*100:.1f}%</td><td>{html.escape(a['used'])}</td></tr>"
            )
        ai_table = (
            "<table><thead><tr><th>Model</th><th>Label</th><th>Confidence</th><th>In verdict</th></tr></thead>"
            f"<tbody>{''.join(ai_rows)}</tbody></table>"
            if ai_rows
            else "<p>No AI model results.</p>"
        )

        ela = sections["ela"]
        if ela:
            ela_block = (
                f"<ul>"
                f"<li><b>Flag:</b> {'ANOMALY' if ela['flag'] else 'OK'}</li>"
                f"<li><b>In verdict:</b> {html.escape(sections['verdict'].get('ela_used', 'No verdict'))}</li>"
                f"<li><b>Mean residual:</b> {ela['mean']:.2f}</li>"
                f"<li><b>Max residual:</b> {ela['max']:.0f}</li>"
                f"<li><b>Ratio &gt; threshold ({ela['threshold']:.0f}):</b> {ela['ratio_above']*100:.2f}%</li>"
                f"</ul>"
            )
        else:
            ela_block = "<p>ELA was not enabled or unavailable.</p>"

        v = sections["verdict"]
        verdict_block = (
            f"<p><b>Label:</b> {html.escape(str(v.get('label', 'Unknown')))}</p>"
            f"<p><b>Score:</b> {v.get('score', 0.0):.3f}</p>"
            f"<p><b>Summary:</b> {html.escape(str(v.get('summary', '')))}</p>"
            f"<p>{html.escape(v.get('breakdown', ''))}</p>"
            if v
            else "<p>No verdict available.</p>"
        )

        agent = sections["agent"]
        evidence_li = "".join(
            f"<li>{html.escape(str(line))}</li>" for line in agent.get("explanation", [])
        )
        agent_block = (
            f"<p><b>Summary:</b> {html.escape(str(agent.get('summary', '')))}</p>"
            f"<ul>{evidence_li}</ul>"
            f"<p><b>Recommendation:</b> {html.escape(str(agent.get('recommendation', '')))}</p>"
        )

        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>IFDS Forensic Report — {html.escape(str(metadata.get('filename', 'image')))}</title>
<style>
body {{ font-family: Arial, sans-serif; margin: 32px; color: #111827; }}
h1, h2 {{ color: #1f2937; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0 24px 0; }}
th, td {{ border: 1px solid #d1d5db; padding: 8px; text-align: left; font-size: 13px; }}
th {{ background: #f3f4f6; }}
.card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 16px; margin: 16px 0; }}
img {{ max-width: 480px; border: 1px solid #e5e7eb; }}
.meta td {{ font-size: 13px; }}
</style>
</head>
<body>
<h1>IFDS Forensic Report</h1>
<p><b>File:</b> {html.escape(str(metadata.get('filename', '')))}</p>
<div class="card">
  <h2>Metadata</h2>
  <table class="meta">
    <tr><td>Format</td><td>{html.escape(str(metadata.get('format', '')))}</td></tr>
    <tr><td>Size (MB)</td><td>{metadata.get('size_mb', 0.0):.3f}</td></tr>
    <tr><td>Resolution</td><td>{metadata.get('width', 0)} x {metadata.get('height', 0)}</td></tr>
    <tr><td>Channels</td><td>{metadata.get('channels', 0)}</td></tr>
  </table>
</div>
{"<div class='card'><h2>Image Preview</h2><img src='data:image/png;base64," + img_b64 + "'/></div>" if img_b64 else ""}
<div class="card">
  <h2>Overall Verdict</h2>
  {verdict_block}
</div>
<div class="card">
  <h2>Classical Detector Results</h2>
  {classical_table}
</div>
<div class="card">
  <h2>AI Model Results</h2>
  {ai_table}
</div>
<div class="card">
  <h2>ELA (Error Level Analysis)</h2>
  {ela_block}
</div>
<div class="card">
  <h2>AI Forensic Analyst</h2>
  {agent_block}
</div>
</body>
</html>
"""

    def generate_pdf(
        self,
        image: np.ndarray,
        metadata: dict[str, Any],
        results: dict[str, Any],
    ) -> bytes:
        if FPDF is None:
            raise RuntimeError("fpdf2 is not installed")

        sections = self._extract_sections(metadata, results)

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        def _safe_multi(text_value: str, line_height: float = 5) -> None:
            pdf.set_x(pdf.l_margin)
            try:
                pdf.multi_cell(
                    0,
                    line_height,
                    _safe_text(text_value),
                    new_x="LMARGIN",
                    new_y="NEXT",
                    wrapmode="CHAR",
                )
            except TypeError:
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(0, line_height, _safe_text(text_value))

        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 18)
        _safe_multi("IFDS Forensic Report", 10)
        pdf.set_font("Helvetica", "", 11)
        _safe_multi(f"File: {metadata.get('filename', '')}", 7)
        _safe_multi(
            f"Format: {metadata.get('format', '')} | "
            f"Size: {metadata.get('size_mb', 0.0):.3f} MB | "
            f"Resolution: {metadata.get('width', 0)}x{metadata.get('height', 0)} | "
            f"Channels: {metadata.get('channels', 0)}",
            7,
        )

        try:
            import tempfile
            png_bytes = _numpy_rgb_to_png_bytes(image)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmpf:
                tmpf.write(png_bytes)
                tmp_path = tmpf.name
            try:
                pdf.set_x(pdf.l_margin)
                pdf.image(tmp_path, w=90)
                pdf.ln(4)
            finally:
                Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass

        pdf.set_font("Helvetica", "B", 13)
        _safe_multi("Overall Verdict", 8)
        pdf.set_font("Helvetica", "", 10)
        v = sections["verdict"]
        if v:
            _safe_multi(
                f"Label: {v.get('label', 'Unknown')}  |  Score: {v.get('score', 0.0):.3f}", 6
            )
            _safe_multi(f"Summary: {v.get('summary', '')}", 6)
            _safe_multi(v.get("breakdown", ""), 6)
        else:
            _safe_multi("No verdict available.", 6)

        pdf.set_font("Helvetica", "B", 13)
        _safe_multi("Classical Detector Results", 8)
        pdf.set_font("Helvetica", "", 9)
        for c in sections["classical"]:
            _safe_multi(
                f"{c['name']}: {'Unavailable' if c['error'] else 'Tampered' if c['is_forged'] else 'Authentic'} | "
                f"conf={c['confidence']*100:.1f}% | matches={c['matches']} | kp={c['keypoints']} | {c['used']}", 5
            )
        if not sections["classical"]:
            _safe_multi("No classical results.", 5)

        pdf.set_font("Helvetica", "B", 13)
        _safe_multi("AI Model Results", 8)
        pdf.set_font("Helvetica", "", 9)
        for a in sections["ai"]:
            _safe_multi(f"{a['name']}: {a['label']} | conf={a['confidence']*100:.1f}% | {a['used']}", 5)
        if not sections["ai"]:
            _safe_multi("No AI model results.", 5)

        pdf.set_font("Helvetica", "B", 13)
        _safe_multi("ELA (Error Level Analysis)", 8)
        pdf.set_font("Helvetica", "", 10)
        ela = sections["ela"]
        if ela:
            _safe_multi(f"Flag: {'ANOMALY' if ela['flag'] else 'OK'}", 6)
            _safe_multi(f"In verdict: {v.get('ela_used', 'No verdict') if v else 'No verdict'}", 6)
            _safe_multi(
                f"Mean: {ela['mean']:.2f} | Max: {ela['max']:.0f} | "
                f"Ratio > {ela['threshold']:.0f}: {ela['ratio_above']*100:.2f}%", 6
            )
        else:
            _safe_multi("ELA was not enabled or unavailable.", 6)

        pdf.set_font("Helvetica", "B", 13)
        _safe_multi("AI Forensic Analyst", 8)
        pdf.set_font("Helvetica", "", 10)
        agent = sections["agent"]
        _safe_multi(f"Summary: {agent.get('summary', '')}", 6)
        for line in agent.get("explanation", []):
            _safe_multi(f"- {line}", 5)
        if agent.get("recommendation"):
            _safe_multi(f"Recommendation: {agent.get('recommendation')}", 6)

        out = bytes(pdf.output())
        if isinstance(out, str):
            return out.encode("latin-1", "replace")
        return bytes(out)
