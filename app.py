"""CivicLens application shell.

Run with:
    streamlit run app.py

The analytical pipeline is local and deterministic. Groq or a local Ollama
model is only used by the reporting page, and only after structured evidence
has been produced.
"""

from __future__ import annotations

import importlib
import os

import streamlit as st

from ui.components import esc, monitor_analysis_job, section
from utils.app_control import ensure_pid_file, request_shutdown, reset_session
from utils.config import get_config
from utils.logging import setup_logging
from utils.state import (
    PAGE_TITLES,
    PAGES,
    groq_api_key,
    groq_key_source,
    init_state,
    navigate,
    ollama_base_url_source,
    report_provider,
)
from utils.theme import inject_css

_NAV_GROUPS = [
    ("Workspace", ("home", "data")),
    ("Evidence", ("overview", "topics", "constructiveness", "coordination", "policy", "arguments", "blindspots")),
    ("Synthesis", ("comparison", "review_integrity", "report")),
    ("System", ("settings",)),
]
_PAGE_LABELS = {key: label for key, label, _ in PAGES}


def _sidebar() -> None:
    with st.sidebar:
        st.markdown(
            """<div class="cl-brand">
<div class="cl-logo">CL</div>
<div>
  <div class="cl-brand-name">CivicLens</div>
  <div class="cl-brand-tag">Feedback intelligence</div>
</div>
</div>""",
            unsafe_allow_html=True,
        )

        current = st.session_state.get("page", "home")
        for group, pages in _NAV_GROUPS:
            st.markdown(f'<div class="cl-nav-label">{group}</div>', unsafe_allow_html=True)
            for page in pages:
                if page not in _PAGE_LABELS:
                    continue
                if st.button(
                    _PAGE_LABELS[page],
                    key=f"nav_{page}",
                    type="primary" if current == page else "secondary",
                    width="stretch",
                ):
                    navigate(page)
                    st.rerun()

        st.divider()
        _sidebar_status()

        st.markdown('<div class="cl-nav-label">Session controls</div>', unsafe_allow_html=True)
        if st.button("↺  Reset session", key="sidebar_reset", width="stretch"):
            st.session_state["show_reset"] = True
            st.session_state["show_exit"] = False
            st.rerun()
        if st.button("⏻  Exit CivicLens", key="sidebar_exit", width="stretch"):
            st.session_state["show_exit"] = True
            st.session_state["show_reset"] = False
            st.rerun()
        st.caption("Exit stops the local Streamlit server process, not just this tab.")


def _sidebar_status() -> None:
    df = st.session_state.get("raw_df")
    results = st.session_state.get("results")
    job = st.session_state.get("analysis_job")
    key = groq_api_key()

    if isinstance(job, dict):
        completed, total, label = job.get("progress", (0, 1, "Working"))
        percent = int(round(100 * completed / max(1, total)))
        analysis, analysis_tone = f"Running · {percent}%", "is-live"
    elif results is not None:
        analysis, analysis_tone = "Ready", ""
    else:
        analysis, analysis_tone = "Not run", "is-muted"

    rows = f"{len(df):,}" if df is not None else "—"
    dataset = st.session_state.get("dataset_name") or "none loaded"
    policy = "loaded" if st.session_state.get("policy_text") else "none"
    provider = report_provider()
    if provider == "ollama":
        reporting, reporting_tone = "ollama · local", ""
    elif key:
        reporting, reporting_tone = "groq · configured", ""
    else:
        reporting, reporting_tone = "offline fallback", "is-muted"

    def line(label: str, value: str, tone: str = "") -> str:
        classes = f" {tone}".strip()
        return (
            f'<div class="cl-status-row"><span>{esc(label)}</span>'
            f'<span class="{classes}">{esc(value)}</span></div>'
        )

    st.markdown('<div class="cl-nav-label">Current session</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cl-status">'
        + line("Dataset", dataset)
        + line("Rows", rows)
        + line("Analysis", analysis, analysis_tone)
        + line("Policy", policy, "" if policy == "loaded" else "is-muted")
        + line("Reporting", reporting, reporting_tone)
        + "</div>",
        unsafe_allow_html=True,
    )
    if provider == "ollama":
        st.caption(f"Ollama URL source: {ollama_base_url_source()}.")
    elif key:
        st.caption(f"Key source: {groq_key_source()}.")


def _toast() -> None:
    value = st.session_state.pop("toast", None)
    if not value:
        return
    if isinstance(value, tuple):
        message = value[0]
    else:
        message = value
    st.toast(str(message))


def _job_monitor() -> None:
    if not isinstance(st.session_state.get("analysis_job"), dict):
        return
    section(
        "Analysis in progress",
        "The workspace stays responsive. Results replace the current view when every step finishes.",
    )
    monitor_analysis_job()
    st.write("")


def _render_page(page: str) -> None:
    if page not in PAGE_TITLES:
        page = "home"
        st.session_state["page"] = page
    try:
        module = importlib.import_module(f"ui.pages.{page}")
        module.render()
    except Exception as exc:  # keep one broken page from taking down the shell
        st.error(f"The **{PAGE_TITLES.get(page, page)}** page could not be rendered.")
        with st.expander("Technical detail", expanded=True):
            st.exception(exc)


@st.dialog("Exit CivicLens")
def _exit_dialog() -> None:
    st.markdown(
        "This will **terminate the local Streamlit server process** that is running CivicLens. "
        "The browser tab will lose its connection and you will need to start the app again."
    )
    st.caption(f"Process ID: {os.getpid()} · results that were not downloaded will be lost.")
    st.warning(
        "Use this only when you are finished. To clear results without stopping the server, use Reset session instead."
    )
    left, right = st.columns(2)
    with left:
        if st.button("Cancel", width="stretch", key="exit_cancel"):
            st.session_state["show_exit"] = False
            st.rerun()
    with right:
        if st.button("Stop the server", type="primary", width="stretch", key="exit_confirm"):
            st.session_state["show_exit"] = False
            request_shutdown()
            st.success("Stopping CivicLens… You can close this tab.")
            st.stop()


@st.dialog("Reset session")
def _reset_dialog() -> None:
    st.markdown(
        "Clear the current analysis, generated reports, and page-level selections. "
        "The server keeps running, so you can load another dataset immediately."
    )
    keep_dataset = st.checkbox(
        "Keep the loaded dataset and policy context",
        value=False,
        key="reset_keep_dataset",
        help="If cleared, the uploaded data, generated profile, policy text, and historical context are removed.",
    )
    if keep_dataset:
        st.caption("Results and reports will be cleared; the dataset and policy stay loaded.")
    else:
        st.caption("The dataset, policy, historical data, profile, results, and reports will all be cleared.")
    left, right = st.columns(2)
    with left:
        if st.button("Cancel", width="stretch", key="reset_cancel"):
            st.session_state["show_reset"] = False
            st.rerun()
    with right:
        if st.button("Reset now", type="primary", width="stretch", key="reset_confirm"):
            reset_session(keep_dataset=keep_dataset)
            st.session_state["page"] = "home"
            st.session_state["toast"] = ("Session reset. The server is still running.", "info")
            st.rerun()


def _dialogs() -> None:
    if st.session_state.get("show_exit"):
        _exit_dialog()
    elif st.session_state.get("show_reset"):
        _reset_dialog()


def main() -> None:
    setup_logging()
    cfg = get_config()
    st.set_page_config(
        page_title="CivicLens · Feedback Intelligence",
        page_icon="🏛️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ensure_pid_file()
    init_state()
    inject_css()
    _sidebar()
    _toast()
    _job_monitor()
    _render_page(st.session_state.get("page", "home"))
    _dialogs()


if __name__ == "__main__":
    main()
