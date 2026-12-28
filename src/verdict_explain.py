"""Explain how each detector was used in the final verdict (display only)."""
from __future__ import annotations

from typing import Any


def usage_status(name: str, error: str | None, verdict: Any) -> str:
    """Say whether a detector's result was counted in the final verdict."""
    if error:
        return "Unavailable"
    for signal in getattr(verdict, "signals", None) or []:
        if signal.name == name:
            if signal.verdict == "Uncertain":
                return "Ignored (below cut-off)"
            return f"Counted as {signal.verdict}"
    return "Not part of verdict"


def score_line(verdict: Any) -> str:
    """One sentence showing the evidence totals and the score bands."""
    return (
        f"Evidence: tampered {verdict.tampered_score:.3f}, authentic {verdict.authentic_score:.3f}. "
        "Score bands: below 0.42 Authentic, 0.42 to below 0.55 Review needed, 0.55 or more Tampered "
        "(Review needed if total evidence is too small)."
    )
