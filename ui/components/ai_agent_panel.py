"""Streamlit component for the AI Forensic Analyst agent."""

from __future__ import annotations

import re

import html
from typing import Any

import streamlit as st

from src.agent.forensics_agent import analyze_with_agent


def _clean_ui_text(value: str) -> str:
    if not value:
        return ""
    value = re.sub(r"<think>.*?</think>", "", value, flags=re.DOTALL | re.IGNORECASE)
    value = re.sub(r"<think>.*$", "", value, flags=re.DOTALL | re.IGNORECASE)
    return value.strip()


def render_ai_agent_panel(
    results: dict[str, Any],
    prefer_llm: bool = True,
    model: str | None = None,
) -> None:
    st.caption(
        "Turns classical, AI-model, ELA, and pair-comparison signals into a cautious "
        "natural-language assessment. Uses local Ollama when available; otherwise "
        "uses the built-in deterministic expert."
    )

    with st.spinner("Generating forensic assessment…"):
        import inspect

        sig = inspect.signature(analyze_with_agent)
        kwargs: dict[str, Any] = {}
        if "prefer_llm" in sig.parameters:
            kwargs["prefer_llm"] = prefer_llm
        if "model" in sig.parameters:
            kwargs["model"] = model
        report = analyze_with_agent(results, **kwargs)
        for _attr in ("summary", "assessment", "raw_text", "text"):
            if hasattr(report, _attr) and isinstance(getattr(report, _attr), str):
                setattr(report, _attr, _clean_ui_text(getattr(report, _attr)))

    badge = "LLM" if report.used_llm else "Rule-based"
    model = html.escape(report.model_name)
    st.markdown(
        f"<div class='ifds-status-strip'>"
        f"<div><strong>{badge}</strong><span>Agent mode</span></div>"
        f"<div><strong>{model}</strong><span>Model / engine</span></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    if report.used_llm and report.raw_text:
        st.markdown(report.raw_text)
        return

    st.markdown(f"**Summary**  \n{html.escape(report.summary)}")

    if report.explanation:
        st.markdown("**Key Evidence**")
        for line in report.explanation:
            st.markdown(f"- {html.escape(line)}")

    if report.recommendation:
        st.markdown("**Recommendation**")
        st.markdown(f"> {html.escape(report.recommendation)}")
