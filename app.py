from __future__ import annotations

import importlib
import os

import streamlit as st

from ui.components import esc, monitor_analysis_job, section
from utils.app_control import ensure_pid_file, request_shutdown, reset_session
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

# --------------------------------------------------------------------------- navigation
# Pages grouped into sections shown as a top bar. Clicking a section opens its
# first page; each page can expose its own subsections internally.
_NAV_SECTIONS: list[tuple[str, tuple[str, ...], str]] = [
    ("Home", ("home",), "Ingest, profile and prepare your data."),
    (
        "Analysis",
        (
            "evidence",
            "overview",
            "topics",
            "constructiveness",
            "coordination",
            "arguments",
            "policy",
            "blindspots",
        ),
        "Explore every analysis view in one dashboard.",
    ),
]
_PAGE_LABELS = {key: label for key, label, _ in PAGES}
_PAGE_ICONS = {key: icon for key, _, icon in PAGES}


def _navigate_from_menu(menu_key: str) -> None:
    """Update the app page after a section dropdown changes."""
    selected = st.session_state.get(menu_key)
    if selected in PAGE_TITLES:
        navigate(selected)


def _top_bar_content() -> None:
    """Compact navigation for the public dashboard."""
    current = st.session_state.get("page", "home")

    cols = st.columns([1.25, 1.25, 1.25, 1.25, 0.5, 0.5], gap="small")
    nav_items = [
        (cols[0], "Home", "home", ""),
        (cols[1], "Analysis", None, ""),
        (cols[2], "Review integrity", "review_integrity", ""),
        (cols[3], "Report", "report", ""),
        (cols[4], "⚙", "settings", "Settings"),
        (cols[5], "⇧", "export", "Export"),
    ]

    with nav_items[0][0]:
        if st.button("Home", key="top_home", type="secondary", width="stretch"):
            navigate("home")
            st.rerun()

    with nav_items[1][0]:
        pages = ("evidence", "overview", "topics", "constructiveness", "coordination", "arguments", "policy", "blindspots")
        active_page = current if current in pages else pages[0]
        menu_key = "top_menu_analysis"
        if menu_key not in st.session_state or st.session_state[menu_key] not in pages:
            st.session_state[menu_key] = active_page
        st.selectbox(
            "Analysis",
            options=list(pages),
            format_func=lambda page: _PAGE_LABELS.get(page, page),
            key=menu_key,
            label_visibility="collapsed",
            on_change=_navigate_from_menu,
            args=(menu_key,),
        )

    for column, label, page, help_text in nav_items[2:]:
        with column:
            if st.button(label, key=f"top_{page}", type="secondary", width="stretch", help=help_text or None):
                navigate(page)
                st.rerun()

    return


def _top_bar() -> None:
    with st.container(key="topbar"):
        _top_bar_content()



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


def _sidebar() -> None:
    """Lean sidebar: session status only. Navigation lives in the top bar."""
    with st.sidebar:
        _sidebar_status()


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
        st.session_state["page"] = "home"
    try:
        module = importlib.import_module(f"ui.pages.{page}")
        module.render()
    except Exception as exc:  # keep one broken page from taking down the shell
        st.error(f"The **{PAGE_TITLES.get(page, page)}** page could not be rendered.")


def _footer() -> None:
    """Quiet footer actions and the single global disclaimer."""
    st.markdown('<div class="cl-footer-rule"></div>', unsafe_allow_html=True)
    left, reset, exit_col = st.columns([5, 1, 1], gap="small")
    with left:
        if st.button("The workspace", key="footer_workspace", type="tertiary"):
            navigate("workspace")
            st.rerun()
    with reset:
        if st.button("Reset", key="footer_reset", type="tertiary"):
            st.session_state["show_reset"] = True
            st.session_state["show_exit"] = False
            st.rerun()
    with exit_col:
        if st.button("Exit", key="footer_exit", type="tertiary"):
            st.session_state["show_exit"] = True
            st.session_state["show_reset"] = False
            st.rerun()
    st.caption("CivicLens supports review. It does not replace human judgment.")


@st.dialog("Exit CivicLens")
def _exit_dialog() -> None:
    st.markdown("This will **terminate the local Streamlit server process**")
    st.caption(f"Process ID: {os.getpid()} · results that were not downloaded will be lost.")
    left, right = st.columns(2)
    with left:
        if st.button("Cancel", width="stretch", key="exit_cancel"):
            st.session_state["show_exit"] = False
            st.rerun()
    with right:
        if st.button("Stop the server", type="primary", width="stretch", key="exit_confirm"):
            st.session_state["show_exit"] = False
            request_shutdown()
            st.success("You can close this tab now.")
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
    st.set_page_config(
        page_title="CivicLens · Feedback Intelligence",
        page_icon="🏛️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    ensure_pid_file()
    init_state()
    inject_css()
    _top_bar()
    _toast()
    _job_monitor()
    _render_page(st.session_state.get("page", "home"))
    _footer()
    _dialogs()


if __name__ == "__main__":
    main()
