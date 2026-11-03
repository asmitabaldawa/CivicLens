"""Landing page."""

from __future__ import annotations

import streamlit as st

from ui.components import esc, metric_row, note, page_heading, plot, sentiment_donut
from utils.state import get_results, has_results, load_demo, navigate
from utils.theme import PRIMARY, SENTIMENT_COLORS


_FEATURES = [
    ("Ingest & profile", "CSV, spreadsheets, JSON, text, Markdown or PDF. Column roles and supportable analyses are detected before anything runs."),
    ("Sentiment & emotion", "Polarity plus frustration, fear, hope and other emotional signals, with per-group breakdowns."),
    ("Topics & trends", "Discover discussion themes and see how negative sentiment moves over time."),
    ("Constructive feedback", "Separate useful criticism from low-information reactions. Negative does not mean useless."),
    ("Similarity signals", "Surface unusually similar comment clusters with time and author context — for review, never accusation."),
    ("Policy clause map", "Connect feedback to specific clauses and compare support, opposition and clarification requests."),
    ("Arguments", "Extract claims, reasons and stance so reasoning can be read alongside volume."),
    ("Blind spots", "Rank rare, specific, evidence-rich themes for human review. Rare is not automatically important."),
    ("TF-IDF vs BM25", "Benchmark the classic baseline against Okapi Best Match 25 on your own labels."),
    ("Review integrity", "Spot rating-tanking spam signals, read the general consensus, and separate constructive criticism from noise."),
    ("Evidence reporting", "Turn structured evidence into a grounded briefing with hosted Groq or a local Ollama model. Offline fallback always available."),
]

_STEPS = [
    ("Ingest any feedback file", "CSV, XLSX, JSON, text, Markdown or PDF, with text pasted directly if preferred."),
    ("Profile the columns", "Roles, missingness and supportable analyses are detected before the pipeline runs."),
    ("Run the adaptive analysis", "Deterministic and local. The core workflow needs no model downloads."),
    ("Explore or report", "Read the evidence, then ask Groq or a local model to explain it — never the other way round."),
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
<div class="cl-eyebrow">Feedback intelligence · policy blind-spot analysis</div>
<h1>Understand what people actually said —<br>and what a frequency count would miss.</h1>
<p class="cl-sub">CivicLens ingests feedback from almost any source, profiles it automatically, and builds a
structured evidence map: sentiment, emotion, topics, constructive reasoning, similarity signals, policy
clauses, arguments and potential blind spots. Groq or a local Ollama model explains the evidence; it does not invent it.</p>
<div class="cl-meta">
<span class="cl-chip">Any-source ingestion</span>
<span class="cl-chip">Adaptive analysis</span>
<span class="cl-chip">Clause-level evidence</span>
<span class="cl-chip">Human review first</span>
</div>
</div>""",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("### Start here")
        st.markdown(
            "The bundled demo is a 391-comment consultation on a smallholder agriculture scheme, "
            "with a nine-section policy document and deliberately planted similarity clusters."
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

    st.write("")
    page_heading("The workspace", "Ten review surfaces, one evidence trail. Nothing is inferred beyond the submitted feedback.")
    st.markdown(_index_html(), unsafe_allow_html=True)

    st.write("")
    note(
        "<strong>Decision support, not a verdict.</strong> Similarity is not proof of coordination. "
        "Sentiment is not policy preference. Rare concerns are not automatically important. "
        "CivicLens analyses only the feedback that was submitted; it makes no claims about people who did not participate.",
        "warn",
    )
