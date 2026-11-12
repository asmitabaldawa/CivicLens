"""Landing page."""

from __future__ import annotations

import streamlit as st

from ui.components import esc, metric_row, note, page_heading, plot, sentiment_donut
from utils.state import get_results, has_results, load_demo, navigate
from utils.theme import PRIMARY, SENTIMENT_COLORS


_FEATURES = [
    ("Add feedback", "Upload your comments."),
    ("Read the tone", "See positive and negative themes."),
    ("Find themes", "See what people discuss."),
    ("Read useful criticism", "Separate detail from noise."),
    ("Review similar comments", "Spot repeated wording."),
    ("Map policy concerns", "Connect comments to clauses."),
    ("Read arguments", "See claims and reasons."),
    ("Find overlooked themes", "Bring rare concerns forward."),
    ("Review integrity", "Check unusual patterns."),
    ("Write a brief", "Turn evidence into a summary."),
]

_STEPS = [
    ("Add feedback", "Upload or use the sample."),
    ("Check the profile", "Confirm the important columns."),
    ("Run the review", "Build the evidence views."),
    ("Read and share", "Explore findings or write a brief."),
]


def _index_html() -> str:
    items = "".join(
        f'<div class="cl-index-item"><div class="cl-index-num">{index:02d}</div>'
        f'<div><div class="cl-index-title">{esc(title)}</div>'
        f'<p class="cl-index-text">{esc(text)}</p></div></div>'
        for index, (title, text) in enumerate(_FEATURES, start=1)
    )
    return f'<div class="cl-index">{items}</div>'


def _steps_html() -> str:
    steps = "".join(
        f'<div class="cl-step"><div class="cl-step-num">{index:02d}</div>'
        f'<div><div class="cl-step-title">{esc(title)}</div>'
        f'<div class="cl-step-text">{esc(text)}</div></div></div>'
        for index, (title, text) in enumerate(_STEPS, start=1)
    )
    return f'<div class="cl-steps">{steps}</div>'


def render() -> None:
    st.markdown(
        """<div class="cl-hero">
<h1>Sentiment Analysis and Policy Feedback</h1>
<p class="cl-sub">One clear path from comments to insight.</p>
</div>""",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("### Start here")
        st.markdown(
            "Start with the sample or your own file."
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Load demo dataset", type="primary", width="stretch"):
                load_demo()
                st.session_state["toast"] = ("Demo dataset loaded. Review the profile, then run the analysis.", "success")
                st.rerun()
        with c2:
            if st.button("Upload your own", width="stretch"):
                navigate("data")
                st.rerun()
        st.caption("Supported: CSV, TSV, XLSX, JSON/JSONL, TXT, Markdown, PDF.")

    with right:
        if has_results():
            results = get_results()
            summary = results["summary"]
            sentiment = summary.get("sentiment") or {}
            metric_row(
                [
                    {"label": "Rows analysed", "value": f"{results.get('n_analyzed', 0):,}", "accent": PRIMARY},
                    {
                        "label": "Negative",
                        "value": f"{sentiment.get('percentages', {}).get('negative', 0):.0f}%",
                        "sub": "of comments",
                        "accent": SENTIMENT_COLORS["negative"],
                    },
                ]
            )
            st.write("")
            plot(sentiment_donut(sentiment.get("counts")), height=235, key="home_donut")
            if st.button("Open the evidence dashboard", type="primary", width="stretch"):
                navigate("overview")
                st.rerun()
        else:
            st.markdown("### How it works")
            st.markdown(_steps_html(), unsafe_allow_html=True)

