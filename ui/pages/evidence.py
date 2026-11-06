"""Project 1-style Analysis dashboard.

This is a navigation layer only: each view delegates to the existing canonical
page implementation, so the dashboard exposes every analysis feature without
creating duplicate analysis code or duplicate result stores.
"""

from __future__ import annotations

import importlib

import streamlit as st

from ui.components import page_heading
from utils.state import get_results


_VIEWS = {
    "Overview": ("home", "High-level dataset and finding summary."),
    "Data Explorer": ("data", "Upload, profile, map columns, and run analysis."),
    "Sentiment": ("sentiment", "Sentiment distribution, confidence, and group comparisons."),
    "Emotion": ("emotion", "Emotion distribution and sentiment/emotion relationships."),
    "Model comparison": ("model_comparison", "Compare lexicon, TF-IDF, BM25, and optional transformer predictions."),
    "Comment explorer": ("comment_explorer", "Search, filter, inspect, and download individual comments."),
    "Topics": ("topics", "Topic discovery, representatives, and topic trends."),
    "Feedback Quality": ("constructiveness", "Constructiveness scores, examples, calibration, and annotation."),
    "Coordination Risk": ("coordination", "Similarity clusters and potential coordination signals."),
    "Argument Analysis": ("arguments", "Claims, reasons, stances, and argument networks."),
    "Policy Analysis": ("policy", "Clause matching, coverage, and clause-level evidence."),
    "Blind-Spot Analysis": ("blindspots", "Rare or overlooked concerns for human review."),
    "Temporal Analysis": ("topics", "Time series, changes, and historical recurrence."),
}


def render() -> None:
    page_heading(
        "Analysis",
        "All CivicLens analysis views in one place, following the Project 1 dashboard layout.",
        icon="◉",
    )
    if get_results() is None:
        st.info("Load data and run the analysis from **Data Explorer** to populate the evidence views.")

    # A horizontal radio is used as a lightweight tab bar. Unlike rendering
    # every Streamlit tab in one pass, it renders only the active page, avoiding
    # duplicate widget/chart keys while keeping every view visible beside the
    # others rather than hiding them behind a dropdown.
    labels = list(_VIEWS)
    selected = st.radio(
        "Evidence views",
        labels,
        horizontal=True,
        key="evidence_dashboard_view",
        label_visibility="collapsed",
    )
    target, description = _VIEWS[selected]
    st.caption(description)
    importlib.import_module(f"ui.pages.{target}").render()
