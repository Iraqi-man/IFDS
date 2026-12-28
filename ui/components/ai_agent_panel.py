"""Streamlit component for the AI Forensic Analyst agent."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.agent.forensics_agent import analyze_with_agent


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
