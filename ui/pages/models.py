"""Models workspace for comparisons, integrity review, and reporting."""

from __future__ import annotations

import importlib

import streamlit as st

from ui.components import page_heading


_VIEWS = {
    "TF-IDF vs BM25": ("comparison", "Retrieval and model comparison benchmarks."),
    "Review integrity": ("review_integrity", "Check evidence quality, consensus, and review signals."),
    "AI Reports": ("report", "Evidence-grounded Groq, Ollama, and offline reports."),
    "Export": ("export", "Download analysed data, evidence bundles, reports, and PDF exports."),
}


def render() -> None:
    page_heading(
        "Models",
        "Compare analytical models, review integrity, and generate or export evidence-grounded reports.",
        icon="⚖",
    )
    labels = list(_VIEWS)
    selected = st.radio(
        "Model views",
        labels,
        horizontal=True,
        key="models_workspace_view",
        label_visibility="collapsed",
    )
    target, description = _VIEWS[selected]
    st.caption(description)
    importlib.import_module(f"ui.pages.{target}").render()
