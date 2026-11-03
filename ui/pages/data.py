"""Data upload, automatic profiling, policy/historical context, and analysis launch."""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from ui.components import (
    badge,
    download_frame,
    empty_state,
    metric_row,
    note,
    page_heading,
    section,
)
from utils.data_loader import (
    load_sample_frame,
    load_sample_policy,
    read_uploaded_file,
)
from utils.profiler import apply_overrides, describe_availability, infer_text_column, normalize_sentiment_labels
from utils.state import (
    clear_analysis,
    get_results,
    navigate,
    refresh_profile,
    set_dataset,
    set_historical,
    set_policy,
    start_job,
)
from utils.theme import ACCENT, MUTED, PRIMARY, SENTIMENT_COLORS

_ROLE_LABELS = {
    "text": "Feedback text (required)",
    "date": "Date / timestamp",
    "author": "Author / respondent ID",
    "category": "Category / respondent type",
    "location": "Location / region",
    "clause": "Policy clause column",
    "sentiment_label": "Existing sentiment labels",
    "emotion_label": "Existing emotion labels",
    "constructiveness_label": "Existing constructiveness labels",
    "rating": "Rating / score",
}


def _signature(uploaded) -> str:
    data = uploaded.getvalue() if hasattr(uploaded, "getvalue") else b""
    return hashlib.md5(data[:200_000] + str(getattr(uploaded, "name", "")).encode()).hexdigest()


def _frame_from_upload(uploaded) -> pd.DataFrame:
    return read_uploaded_file(uploaded)


def _add_source_and_ids(frame: pd.DataFrame, source_file: str) -> pd.DataFrame:
    """Tag a loaded frame with its source file and stable per-row record IDs."""
    out = frame.copy()
    out["source_file"] = source_file
    if "record_id" not in out.columns:
        out.insert(
            0,
            "record_id",
            [f"{source_file}::{idx}" for idx in range(len(out))],
        )
    return out


def _combine_uploads(frames: list[pd.DataFrame], names: list[str]) -> pd.DataFrame:
    """Concatenate multiple uploads into one frame with source identifiers.

    Different column structures are handled by pandas outer-join alignment;
    missing cells are preserved as NA so the profiler can report them.
    """
    tagged = [_add_source_and_ids(frame, name) for frame, name in zip(frames, names)]
    combined = pd.concat(tagged, ignore_index=True, sort=False)
    # Deterministic ordering so re-uploads give stable record IDs.
    combined = combined.sort_values(["source_file", "record_id"], kind="mergesort").reset_index(drop=True)
    combined = combined.reset_index(drop=True)
    combined["record_id"] = [f"{row['source_file']}::{idx}" for idx, row in combined.iterrows()]
    combined.attrs["source_file"] = "; ".join(names)
    return combined


def _extract_text_document(uploaded) -> str:
    frame = read_uploaded_file(uploaded)
    if frame is None or len(frame) == 0:
        return ""
    if "text" in frame.columns:
        values = frame["text"].dropna().astype(str).tolist()
    else:
        text_col = infer_text_column(frame) or frame.columns[0]
        values = frame[text_col].dropna().astype(str).tolist()
    return "\n".join(value for value in values if value.strip())


def _render_upload() -> None:
    section("Upload feedback", "Any tabular or text source. The profiler adapts to the columns you provide.")
    uploaded = st.file_uploader(
        "Drop feedback file(s)",
        type=["csv", "tsv", "xlsx", "xls", "xlsm", "json", "jsonl", "ndjson", "txt", "md", "markdown", "pdf"],
        accept_multiple_files=True,
        key="feedback_uploader",
        help="CSV, Excel, JSON, JSONL, TXT, Markdown or PDF. You may upload several files at once; they are combined into one dataset with a source_file column and stable record IDs.",
    )
    if uploaded is not None:
        signature = _signature(uploaded[0]) if len(uploaded) == 1 else "multi:" + ",".join(
            _signature(f) for f in uploaded
        )
        if st.session_state.get("last_upload_signature") != signature:
            try:
                frames = [_frame_from_upload(f) for f in uploaded]
                names = [getattr(f, "name", f"file_{idx}") for idx, f in enumerate(uploaded)]
                if len(frames) == 1:
                    frame = frames[0]
                    frame.attrs["source_file"] = names[0]
                else:
                    frame = _combine_uploads(frames, names)
                if frame is None or len(frame) == 0:
                    raise ValueError("The uploaded files contained no readable rows.")
                st.session_state["last_upload_signature"] = signature
                set_dataset(frame, " + ".join(names), {"kind": "upload", "file_count": len(uploaded)})
                st.session_state["toast"] = (
                    f"Loaded {len(frame):,} rows from {len(uploaded)} file(s). Check the detected schema.",
                    "success",
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Could not read the uploaded file(s): {exc}")
                st.session_state["last_upload_signature"] = signature

    left, right = st.columns([1, 1])
    with left:
        if st.button("Load the demo dataset", width="stretch"):
            frame = load_sample_frame("civic_feedback")
            st.session_state["policy_text"] = load_sample_policy()
            st.session_state["policy_name"] = "civic_policy.txt"
            set_dataset(frame, "civic_feedback.csv", {"kind": "sample"})
            st.session_state["toast"] = ("Demo feedback and policy loaded.", "success")
            st.rerun()
    with right:
        if st.button("Clear the dataset", width="stretch", disabled=st.session_state.get("raw_df") is None):
            set_dataset(None, "")
            st.session_state["policy_text"] = ""
            st.session_state["policy_name"] = ""
            st.session_state["last_upload_signature"] = None
            st.session_state["toast"] = ("Dataset cleared.", "info")
            st.rerun()


def _render_preview() -> None:
    df: pd.DataFrame | None = st.session_state.get("raw_df")
    if df is None:
        empty_state(
            "No dataset loaded",
            "Upload a feedback file or load the demonstration dataset. CivicLens will then detect the column roles and available analyses.",
            icon="▤",
        )
        return

    profile = st.session_state.get("profile")
    quality = profile.to_dict() if profile is not None else {}
    metric_row(
        [
            {"label": "Rows", "value": f"{len(df):,}", "accent": PRIMARY},
            {"label": "Columns", "value": f"{len(df.columns):,}", "accent": ACCENT},
            {"label": "Duplicate rows", "value": f"{quality.get('duplicate_rows', 0):,}", "sub": "exact matches", "accent": "#F59E0B"},
            {"label": "Missing cells", "value": f"{quality.get('missing_cells', 0):,}", "accent": "#EF4444"},
        ]
    )
    st.write("")
    section("Preview", f"First 50 of {len(df):,} rows")
    st.dataframe(df.head(50), width="stretch", height=280)
    download_frame(df, "civiclens_dataset_preview.csv", "Download the full dataset", key="download_raw_dataset")


def _render_profile() -> None:
    df: pd.DataFrame | None = st.session_state.get("raw_df")
    profile = st.session_state.get("profile")
    if df is None or profile is None:
        return

    section("Detected schema", "Only analyses supported by the available columns will run.")
    st.dataframe(profile.display_frame(), width="stretch", height=260)

    section("Capabilities")
    availability = describe_availability(profile)
    columns = st.columns(3)
    for index, (label, available, reason) in enumerate(availability):
        with columns[index % 3]:
            kind = "ok" if available else "warn"
            st.markdown(
                f"""<div class="cl-card" style="min-height:118px;margin-bottom:12px">
<div style="display:flex;justify-content:space-between;gap:8px;align-items:center">
<strong style="font-size:0.92rem">{label}</strong>{badge('available' if available else 'unavailable', kind)}
</div>
<div style="color:{MUTED};font-size:0.78rem;line-height:1.5;margin-top:8px">{reason}</div>
</div>""",
                unsafe_allow_html=True,
            )

    section("Column mapping", "Override the automatic detection when it is wrong.")
    with st.expander("Adjust detected roles", expanded=profile.text_col is None):
        detected = profile.role_map()
        options = ["(auto-detect)"] + [str(column) for column in df.columns]
        with st.form("role_mapping_form"):
            selections: dict[str, str | None] = {}
            cols = st.columns(2)
            for index, (role, label) in enumerate(_ROLE_LABELS.items()):
                current = detected.get(role)
                default_index = options.index(current) if current in options else 0
                with cols[index % 2]:
                    choice = st.selectbox(label, options, index=default_index, key=f"role_{role}")
                selections[role] = None if choice == "(auto-detect)" else choice
            submitted = st.form_submit_button("Apply column mapping", type="primary")
            if submitted:
                overrides = {role: value for role, value in selections.items() if value is not None}
                st.session_state["profile_overrides"] = overrides
                refresh_profile()
                clear_analysis()
                st.session_state["toast"] = ("Column mapping applied. Re-run the analysis to refresh results.", "success")
                st.rerun()
        if st.button("Reset to auto-detection", key="reset_role_mapping"):
            st.session_state["profile_overrides"] = {}
            refresh_profile()
            clear_analysis()
            st.rerun()

    if profile.warnings:
        for warning in profile.warnings:
            note(warning, "warn")

    if profile.text_col:
        note(f"Primary feedback column: <code>{profile.text_col}</code>. All text analyses use this column.", "ok")
    else:
        note("No usable text column was detected. Choose one under <strong>Column mapping</strong> before running the analysis.", "danger")


def _render_policy() -> None:
    section("Policy or document context", "Optional. Enables clause-level mapping.")
    current = st.session_state.get("policy_text") or ""
    if current:
        st.markdown(
            f"<div style='margin-bottom:10px'>{badge('policy loaded', 'ok')} "
            f"<strong>{st.session_state.get('policy_name') or 'Policy document'}</strong> · {len(current):,} characters</div>",
            unsafe_allow_html=True,
        )
        with st.expander("Preview the policy text"):
            st.text(current[:6000] + ("…" if len(current) > 6000 else ""))
        if st.button("Remove policy", key="remove_policy"):
            set_policy("", "")
            st.session_state["toast"] = ("Policy removed. Clause mapping is now unavailable.", "info")
            st.rerun()

    upload_tab, paste_tab, demo_tab = st.tabs(["Upload document", "Paste text", "Demo policy"])
    with upload_tab:
        uploaded = st.file_uploader(
            "Policy document",
            type=["txt", "md", "markdown", "pdf", "csv"],
            key="policy_uploader",
            help="Numbered clauses are detected automatically from lines such as '2.1 ...'.",
        )
        if uploaded is not None:
            signature = _signature(uploaded)
            if st.session_state.get("policy_upload_signature") != signature:
                try:
                    text = _extract_text_document(uploaded)
                    if not text.strip():
                        raise ValueError("No text could be extracted from the document.")
                    st.session_state["policy_upload_signature"] = signature
                    set_policy(text, uploaded.name)
                    st.session_state["toast"] = ("Policy document loaded. Clause mapping is now available.", "success")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not read the policy document: {exc}")
    with paste_tab:
        pasted = st.text_area("Paste policy text", height=220, key="policy_paste", placeholder="1. Purpose\n1.1 ...\n\n2. Eligibility\n2.1 ...")
        if st.button("Use pasted text", key="use_pasted_policy", disabled=not pasted.strip()):
            set_policy(pasted, "Pasted policy")
            st.session_state["toast"] = ("Pasted policy loaded.", "success")
            st.rerun()
    with demo_tab:
        st.caption("A nine-section smallholder agriculture scheme with 38 extractable clauses.")
        if st.button("Use the demo policy", key="use_demo_policy"):
            set_policy(load_sample_policy(), "civic_policy.txt")
            st.session_state["toast"] = ("Demo policy loaded.", "success")
            st.rerun()


def _render_historical() -> None:
    section("Historical comparison", "Optional. Compare recurring concerns across consultations.")
    texts = st.session_state.get("historical_texts")
    if texts:
        st.markdown(
            f"{badge('historical data loaded', 'ok')} <strong>{st.session_state.get('historical_name')}</strong> · "
            f"{len(texts):,} comments",
            unsafe_allow_html=True,
        )
        if st.button("Remove historical data", key="remove_historical"):
            set_historical(None)
            st.session_state["toast"] = ("Historical dataset removed.", "info")
            st.rerun()
    uploaded = st.file_uploader(
        "Historical feedback file",
        type=["csv", "tsv", "xlsx", "xls", "json", "jsonl", "txt", "md", "pdf"],
        key="historical_uploader",
        help="A previous consultation or earlier feedback round.",
    )
    if uploaded is not None:
        signature = _signature(uploaded)
        if st.session_state.get("historical_upload_signature") != signature:
            try:
                frame = _frame_from_upload(uploaded)
                text_col = infer_text_column(frame)
                if not text_col:
                    raise ValueError("No text column was detected in the historical file.")
                values = frame[text_col].dropna().astype(str).tolist()
                sentiments = None
                for candidate in ("sentiment_label", "sentiment", "label"):
                    if candidate in frame.columns:
                        sentiments = normalize_sentiment_labels(frame[candidate]).astype("string").tolist()
                        break
                st.session_state["historical_upload_signature"] = signature
                set_historical(values, uploaded.name, sentiments)
                st.session_state["toast"] = (f"Loaded {len(values):,} historical comments.", "success")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not read the historical file: {exc}")


def _render_run_panel() -> None:
    df: pd.DataFrame | None = st.session_state.get("raw_df")
    profile = st.session_state.get("profile")
    results = get_results()

    section("Run the analysis", "Structured evidence is produced locally before any LLM is involved.")
    job = st.session_state.get("analysis_job")
    if isinstance(job, dict):
        note(
            "Analysis is running in the background. Progress and the stop control are shown at the top of the "
            "workspace, so you can keep using the rest of the app while it finishes.",
            "info",
        )
        return

    if st.session_state.get("analysis_error"):
        note(f"<strong>Analysis failed.</strong> {st.session_state['analysis_error']}", "danger")

    if df is None or profile is None or not profile.text_col:
        empty_state(
            "Nothing to analyse yet",
            "Load a dataset and confirm a feedback text column. The run button will appear once the basics are ready.",
            icon="▤",
        )
        return

    settings = st.session_state.get("settings", {})
    engine_labels = {
        "lexicon": "Lexicon baseline",
        "tfidf": "TF-IDF + Logistic Regression",
        "bm25": "BM25 + Logistic Regression",
        "transformer": "Transformer (optional)",
    }
    metric_row(
        [
            {"label": "Feedback rows", "value": f"{len(df):,}", "accent": PRIMARY},
            {"label": "Text column", "value": profile.text_col, "sub": "auto-detected", "accent": ACCENT},
            {"label": "Policy", "value": "Loaded" if st.session_state.get("policy_text") else "None", "accent": "#0EA5A4"},
            {"label": "Analysis cap", "value": f"{int(settings.get('max_rows', 5000)):,}", "sub": "rows", "accent": "#F59E0B"},
        ]
    )
    st.write("")
    st.caption(
        f"Sentiment: {engine_labels.get(settings.get('sentiment_backend'), settings.get('sentiment_backend'))} · "
        f"Topics: {str(settings.get('topic_method', 'lda')).upper()} · "
        f"Similarity: {str(settings.get('similarity_method', 'tfidf')).upper()} · "
        f"Constructiveness: {'hybrid' if settings.get('use_constructiveness_classifier') else 'heuristic'}"
    )

    if profile.sentiment_label_col:
        st.caption(
            f"The dataset contains sentiment labels in `{profile.sentiment_label_col}`. "
            "They are used for validation and can also train the TF-IDF/BM25 backends."
        )
    if not profile.date_col:
        st.caption("No date column detected, so temporal analysis will be skipped.")
    if not (st.session_state.get("policy_text") or profile.clause_col):
        st.caption("No policy document or clause column, so clause mapping will be skipped.")

    if results is not None:
        note(
            f"<strong>Results are ready.</strong> {results.get('n_analyzed', 0):,} comments analysed in "
            f"{results.get('elapsed_seconds', 0):.1f}s. Re-running replaces the current results.",
            "ok",
        )
        c1, c2, c3 = st.columns([1, 1, 1.2])
        with c1:
            if st.button("Open the dashboard", type="primary", width="stretch"):
                navigate("overview")
                st.rerun()
        with c2:
            if st.button("Run again", width="stretch"):
                _launch_job(df, profile, settings)
        with c3:
            download_frame(
                results["df"],
                "civiclens_analysed_feedback.csv",
                "Download analysed comments",
                key="download_analysed_feedback",
            )
    else:
        if st.button("Run the analysis", type="primary", width="stretch"):
            _launch_job(df, profile, settings)


def _launch_job(df, profile, settings) -> None:
    config = dict(settings)
    config["historical_texts"] = st.session_state.get("historical_texts")
    config["historical_sentiment"] = st.session_state.get("historical_sentiment")
    config["historical_name"] = st.session_state.get("historical_name") or None
    config["policy_name"] = st.session_state.get("policy_name") or None
    start_job(
        df,
        profile.text_col,
        profile,
        st.session_state.get("policy_text") or None,
        config,
    )
    st.session_state["toast"] = ("Analysis started.", "info")
    st.rerun()


def _consume_upload_reset() -> None:
    """Clear uploader widgets before they are instantiated after a session reset."""
    if not st.session_state.pop("_clear_upload_widgets", False):
        return
    for key in ("feedback_uploader", "policy_uploader", "historical_uploader", "policy_paste"):
        st.session_state.pop(key, None)


def render() -> None:
    _consume_upload_reset()
    page_heading(
        "Data & profile",
        "Bring in feedback, inspect what the dataset can support, add a policy document if you have one, then run the adaptive pipeline.",
        icon="▤",
    )
    tab_upload, tab_profile, tab_policy, tab_history, tab_run = st.tabs(
        ["1 · Upload", "2 · Profile", "3 · Policy", "4 · Historical", "5 · Run"]
    )
    with tab_upload:
        _render_upload()
        st.write("")
        _render_preview()
    with tab_profile:
        _render_profile()
    with tab_policy:
        _render_policy()
    with tab_history:
        _render_historical()
    with tab_run:
        _render_run_panel()
