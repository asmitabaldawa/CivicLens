"""Visual system for CivicLens: CSS, palette, and Plotly defaults.

The design language is deliberately minimal: white canvas, ink typography,
hairline rules, square corners, and a single muted brick accent reserved for
negative/attention states. No gradients, shadows, or pill shapes.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

INK = "#111111"
MUTED = "#6B6B6B"
FAINT = "#9B9B9B"
BORDER = "#E5E5E5"
SOFT = "#F6F6F6"
SURFACE = "#FFFFFF"
CANVAS = "#FFFFFF"

PRIMARY = INK
PRIMARY_DARK = "#000000"
ACCENT = "#B3402F"

SENTIMENT_COLORS = {
    "positive": "#111111",
    "neutral": "#B8B8B8",
    "negative": "#B3402F",
}
EMOTION_COLORS = {
    "anger": "#B3402F",
    "fear": "#3F3F3F",
    "frustration": "#8A6A4F",
    "hope": "#5F6B5A",
    "joy": "#7C7C7C",
    "sadness": "#A8A8A8",
    "surprise": "#C2A878",
    "neutral": "#D9D9D9",
}
STANCE_COLORS = {
    "Support": "#111111",
    "Positive": "#111111",
    "Oppose": "#B3402F",
    "Negative": "#B3402F",
    "Concern": "#8A6A4F",
    "Neutral": "#B8B8B8",
}
CATEGORICAL = ["#111111", "#B3402F", "#5F6B5A", "#8A6A4F", "#7C7C7C", "#B8B8B8", "#C2A878", "#D9D9D9"]
GRAY_RAMP = ["#111111", "#3F3F3F", "#6B6B6B", "#8C8C8C", "#ABABAB", "#C9C9C9", "#E2E2E2"]

# Shared chart scales: neutral grayscale, plus a muted brick ramp for intensity.
INK_SCALE = [[0, "#F7F7F7"], [0.5, "#C9C9C9"], [1, "#111111"]]
ACCENT_SCALE = [[0, "#F7F4F1"], [0.5, "#D8B0A8"], [1, "#B3402F"]]

_CSS = """
<style>
:root {
  --cl-ink: #111111;
  --cl-muted: #6B6B6B;
  --cl-faint: #9B9B9B;
  --cl-border: #E5E5E5;
  --cl-soft: #F6F6F6;
  --cl-surface: #FFFFFF;
  --cl-canvas: #FFFFFF;
  --cl-accent: #B3402F;
}

html { -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility; }
html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: "Helvetica Neue", Helvetica, "Segoe UI", Arial, sans-serif;
}
::selection { background: #111111; color: #FFFFFF; }
.stApp { background: var(--cl-canvas); }
.block-container, [data-testid="stMainBlockContainer"] {
  padding-top: 2.6rem;
  padding-bottom: 5rem;
  max-width: 1180px;
}
[data-testid="stSidebar"] {
  background: #FFFFFF;
  border-right: 1px solid var(--cl-border);
}
[data-testid="stSidebarContent"], [data-testid="stSidebar"] > div:first-child {
  background: transparent;
}
[data-testid="stSidebar"] .block-container { padding-top: 0.5rem; }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }

h1, h2, h3, h4, h5 {
  color: var(--cl-ink);
  font-weight: 500;
  letter-spacing: -0.03em;
}
h1 { font-size: 2.2rem; line-height: 1.08; }
h2 { font-size: 1.55rem; line-height: 1.15; margin-top: 1.9rem; }
h3 { font-size: 1.05rem; line-height: 1.25; }
h4 { font-size: 0.95rem; }
p, li, label, span { color: var(--cl-ink); }
p { line-height: 1.65; }
a, a:visited {
  color: var(--cl-ink);
  text-decoration: underline;
  text-decoration-thickness: 1px;
  text-underline-offset: 3px;
}
a:hover { color: var(--cl-accent); }
hr { border: 0; border-top: 1px solid var(--cl-border); margin: 1.4rem 0; }
code {
  background: #F3F3F3; color: #2B2B2B; border-radius: 0;
  padding: 1px 4px; font-size: 0.86em;
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
}
[data-testid="stCaptionContainer"], .stCaption { color: var(--cl-muted); }
[data-testid="stCaptionContainer"] p { color: var(--cl-muted); font-size: 0.78rem; line-height: 1.55; }

/* ---------------------------------------------------------------- masthead */
.cl-hero {
  background: transparent;
  border: 0;
  border-bottom: 1px solid var(--cl-ink);
  border-radius: 0;
  padding: 0 0 26px 0;
  margin: 0 0 30px 0;
  box-shadow: none;
}
.cl-eyebrow {
  display: block;
  font-size: 10px; font-weight: 600; letter-spacing: 0.16em;
  text-transform: uppercase; color: var(--cl-muted);
  background: none; border: 0; border-radius: 0; padding: 0;
  margin: 0 0 16px 0;
}
.cl-hero h1 {
  font-size: clamp(2.1rem, 3.4vw, 3rem);
  line-height: 1.05; margin: 0 0 18px 0; font-weight: 500;
  letter-spacing: -0.045em; max-width: 980px;
}
.cl-hero p.cl-sub {
  font-size: 0.97rem; color: #5A5A5A; max-width: 760px;
  margin: 0; line-height: 1.7;
}
.cl-hero .cl-meta { display: flex; flex-wrap: wrap; margin-top: 24px; }
.cl-chip {
  display: inline-flex; align-items: baseline;
  background: none; border: 0; border-radius: 0;
  border-left: 1px solid #D8D8D8;
  padding: 0 14px; font-size: 10px; font-weight: 500;
  letter-spacing: 0.1em; text-transform: uppercase; color: var(--cl-muted);
}
.cl-chip:first-child { padding-left: 0; border-left: 0; }
.cl-chip strong { color: var(--cl-ink); font-weight: 600; margin-left: 6px; letter-spacing: 0.04em; }

/* ---------------------------------------------------------------- sidebar */
.cl-brand {
  display: flex; align-items: center; gap: 10px;
  padding: 2px 0 18px 0; margin-bottom: 4px;
  border-bottom: 1px solid var(--cl-border);
}
.cl-logo {
  width: 26px; height: 26px; border-radius: 0;
  display: flex; align-items: center; justify-content: center;
  background: var(--cl-ink); color: #FFFFFF;
  font-weight: 600; font-size: 8px; letter-spacing: 0.06em;
  box-shadow: none;
}
.cl-brand-name { font-size: 1rem; font-weight: 600; line-height: 1.1; letter-spacing: -0.02em; }
.cl-brand-tag {
  font-size: 9px; color: var(--cl-faint); letter-spacing: 0.1em;
  text-transform: uppercase; margin-top: 4px;
}
.cl-nav-label {
  font-size: 9.5px; font-weight: 600; letter-spacing: 0.16em;
  text-transform: uppercase; color: var(--cl-faint);
  margin: 20px 0 6px 0;
}
[data-testid="stSidebar"] .stButton > button {
  border-radius: 0; border: 0; box-shadow: none;
  background: transparent; color: #4A4A4A;
  font-weight: 500; font-size: 0.84rem;
  text-align: left; justify-content: flex-start;
  padding: 0.32rem 0.5rem; min-height: 1.9rem;
}
[data-testid="stSidebar"] .stButton > button > div {
  justify-content: flex-start; width: 100%;
}
[data-testid="stSidebar"] .stButton > button p { text-align: left; width: 100%; }
[data-testid="stSidebar"] .stButton > button:hover {
  background: var(--cl-soft); color: var(--cl-ink);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: transparent; border: 0; box-shadow: inset 2px 0 0 var(--cl-ink);
  color: var(--cl-ink); font-weight: 600; padding-left: 0.65rem;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
  background: var(--cl-soft);
}
.cl-status { border-top: 1px solid var(--cl-border); padding-top: 8px; }
.cl-status-row {
  display: flex; justify-content: space-between; gap: 10px;
  padding: 3px 0; font-size: 0.71rem;
}
.cl-status-row > span:first-child { color: var(--cl-faint); letter-spacing: 0.04em; }
.cl-status-row > span:last-child {
  color: var(--cl-ink); text-align: right; max-width: 152px;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.cl-status-row .is-muted { color: var(--cl-faint); }
.cl-status-row .is-live { color: var(--cl-accent); }

/* ---------------------------------------------------------------- structure */
.cl-metric {
  border-top: 1px solid var(--cl-ink);
  padding-top: 12px; height: 100%;
}
.cl-metric-label {
  font-size: 9.5px; font-weight: 600; letter-spacing: 0.11em;
  text-transform: uppercase; color: var(--cl-muted);
}
.cl-metric-value {
  font-size: 1.95rem; font-weight: 500; letter-spacing: -0.045em;
  color: var(--cl-ink); line-height: 1.1; margin-top: 10px;
}
.cl-metric-sub { font-size: 0.72rem; color: var(--cl-muted); margin-top: 5px; line-height: 1.45; }

.cl-card {
  background: var(--cl-surface); border: 1px solid var(--cl-border);
  border-radius: 0; padding: 16px 18px; box-shadow: none; height: 100%;
}
.cl-section {
  display: flex; align-items: baseline; justify-content: space-between;
  gap: 16px; margin: 2.1rem 0 0.9rem 0;
  padding-top: 0.8rem; border-top: 1px solid var(--cl-border);
}
.cl-section h3 { margin: 0; font-size: 0.95rem; font-weight: 600; }
.cl-section span {
  color: var(--cl-faint); font-size: 9.5px; letter-spacing: 0.08em;
  text-transform: uppercase; text-align: right;
}

.cl-badge {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 1px 6px; border: 1px solid #D8D8D8; border-radius: 0;
  background: transparent; font-size: 9.5px; font-weight: 600;
  letter-spacing: 0.08em; text-transform: uppercase; color: #444444;
}
.cl-badge.positive { border-color: var(--cl-ink); color: var(--cl-ink); }
.cl-badge.neutral { border-color: #D8D8D8; color: #777777; }
.cl-badge.negative { border-color: var(--cl-accent); color: var(--cl-accent); }
.cl-badge.info { border-color: var(--cl-ink); color: var(--cl-ink); }
.cl-badge.warn { border-color: #8A6A4F; color: #8A6A4F; }
.cl-badge.ok { border-color: #5F6B5A; color: #5F6B5A; }

.cl-note {
  border: 0; border-left: 2px solid var(--cl-ink);
  border-radius: 0; padding: 12px 16px;
  background: var(--cl-soft); color: #333333;
  font-size: 0.84rem; line-height: 1.65;
}
.cl-note.warn { border-left-color: #8A6A4F; }
.cl-note.ok { border-left-color: #5F6B5A; }
.cl-note.danger { border-left-color: var(--cl-accent); }
.cl-note strong { color: var(--cl-ink); }

.cl-comment {
  background: transparent; border: 0; border-left: 1px solid #C9C9C9;
  border-radius: 0; padding: 2px 0 2px 14px; margin-bottom: 14px;
  font-size: 0.88rem; line-height: 1.65; color: #2B2B2B;
}
.cl-comment .cl-comment-meta {
  display: flex; flex-wrap: wrap; gap: 10px;
  font-size: 10px; letter-spacing: 0.04em; color: var(--cl-faint); margin-top: 6px;
}
.cl-empty {
  text-align: left; padding: 34px 0;
  background: transparent; border: 0;
  border-top: 1px solid var(--cl-ink); border-bottom: 1px solid var(--cl-border);
}
.cl-empty .cl-empty-icon { display: none; }
.cl-empty h3 { margin: 0 0 6px 0; font-size: 1.15rem; font-weight: 500; }
.cl-empty p { color: var(--cl-muted); max-width: 620px; margin: 0 0 18px 0; line-height: 1.65; }

/* Home: numbered index lists */
.cl-index { display: grid; grid-template-columns: 1fr 1fr; column-gap: 44px; }
.cl-index-item {
  display: grid; grid-template-columns: 30px 1fr; gap: 10px;
  border-top: 1px solid var(--cl-border); padding: 15px 0 17px 0;
}
.cl-index-num { font-size: 10px; letter-spacing: 0.08em; color: var(--cl-faint); padding-top: 2px; }
.cl-index-title { font-size: 0.92rem; font-weight: 500; letter-spacing: -0.01em; }
.cl-index-text { color: var(--cl-muted); font-size: 0.8rem; line-height: 1.55; margin: 4px 0 0 0; }
.cl-steps { border-top: 1px solid var(--cl-ink); }
.cl-step {
  display: grid; grid-template-columns: 30px 1fr; gap: 10px;
  padding: 11px 0; border-bottom: 1px solid var(--cl-border);
}
.cl-step-num { font-size: 10px; letter-spacing: 0.08em; color: var(--cl-faint); padding-top: 2px; }
.cl-step-title { font-size: 0.86rem; font-weight: 500; }
.cl-step-text { color: var(--cl-muted); font-size: 0.78rem; line-height: 1.5; margin-top: 2px; }

/* ---------------------------------------------------------------- controls */
.stTabs [data-baseweb="tab-list"] {
  gap: 26px; background: transparent; padding: 0;
  border: 0; border-bottom: 1px solid var(--cl-border); border-radius: 0;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 0; padding: 10px 0; background: transparent;
  font-weight: 500; font-size: 0.85rem; color: #777777;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--cl-ink); }
.stTabs [aria-selected="true"] { background: transparent !important; color: var(--cl-ink) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--cl-ink); height: 1px; }
.stTabs [data-baseweb="tab-border"] { display: none; }

div[data-testid="stMetric"] {
  background: transparent; border: 0; border-top: 1px solid var(--cl-border);
  border-radius: 0; padding: 10px 0 0 0;
}
div[data-testid="stMetricLabel"] p {
  color: var(--cl-muted); text-transform: uppercase;
  letter-spacing: 0.09em; font-size: 9.5px; font-weight: 600;
}
div[data-testid="stMetricValue"] { font-weight: 500; letter-spacing: -0.03em; }

div[data-testid="stDataFrame"] {
  border-radius: 0; overflow: hidden; border: 1px solid var(--cl-border);
}
[data-testid="stExpander"] {
  background: #FFFFFF; border: 1px solid var(--cl-border); border-radius: 0;
}
[data-testid="stExpander"] summary { font-weight: 500; font-size: 0.85rem; }
div[data-testid="stForm"] {
  border: 1px solid var(--cl-border); border-radius: 0; padding: 1.2rem 1.2rem 0.6rem 1.2rem;
  background: #FFFFFF;
}

.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius: 0; border: 1px solid var(--cl-ink);
  background: #FFFFFF; color: var(--cl-ink);
  font-weight: 500; font-size: 0.8rem; letter-spacing: 0.015em;
  padding: 0.34rem 0.9rem; min-height: 2.1rem; box-shadow: none;
  transition: background 120ms ease, color 120ms ease, border-color 120ms ease;
}
.stButton > button p, .stDownloadButton > button p, .stFormSubmitButton > button p,
.stButton > button span, .stDownloadButton > button span, .stFormSubmitButton > button span {
  color: inherit; margin: 0;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
  background: var(--cl-ink); color: #FFFFFF; border-color: var(--cl-ink);
}
.stButton > button:focus:not(:active), .stDownloadButton > button:focus:not(:active),
.stFormSubmitButton > button:focus:not(:active) {
  border-color: var(--cl-ink); box-shadow: 0 0 0 1px var(--cl-ink); color: var(--cl-ink);
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
  background: var(--cl-ink); color: #FFFFFF; border-color: var(--cl-ink);
}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
  background: #000000; border-color: #000000;
}
.stButton > button[kind="primary"]:focus:not(:active),
.stDownloadButton > button[kind="primary"]:focus:not(:active),
.stFormSubmitButton > button[kind="primary"]:focus:not(:active) {
  background: var(--cl-ink); color: #FFFFFF; box-shadow: 0 0 0 1px var(--cl-ink);
}
.stButton > button:disabled, .stDownloadButton > button:disabled,
.stFormSubmitButton > button:disabled { opacity: 0.35; background: #FFFFFF; color: var(--cl-ink); }

[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
  border-radius: 0 !important; background: #FFFFFF !important;
  border-color: #D8D8D8 !important; box-shadow: none !important;
}
[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within,
[data-baseweb="select"] > div:focus-within {
  border-color: var(--cl-ink) !important; box-shadow: 0 0 0 1px var(--cl-ink) !important;
}
[data-testid="stFileUploaderDropzone"] {
  background: #FAFAFA; border: 1px dashed #C9C9C9; border-radius: 0;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--cl-ink); }

[data-testid="stProgress"] [role="progressbar"] { background: #EDEDED !important; border-radius: 0 !important; }
[data-testid="stProgress"] [role="progressbar"] > div { background: var(--cl-ink) !important; border-radius: 0 !important; }
[data-testid="stAlert"] {
  border-radius: 0; background: var(--cl-soft);
  border: 1px solid var(--cl-border); border-left: 2px solid var(--cl-ink);
  color: #2B2B2B;
}
[data-testid="stAlert"] p { color: #2B2B2B; }
[data-testid="stToast"], .stToast {
  border-radius: 0; background: #FFFFFF;
  border: 1px solid var(--cl-ink); box-shadow: none;
}
[data-testid="stFileUploaderDropzone"] button {
  border-radius: 0; border: 1px solid var(--cl-ink);
  background: #FFFFFF; color: var(--cl-ink);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

@media (max-width: 900px) {
  .block-container, [data-testid="stMainBlockContainer"] { padding-left: 1rem; padding-right: 1rem; }
  .cl-hero h1 { font-size: 2.05rem; }
  .cl-index { grid-template-columns: 1fr; }
  .cl-chip { border-left: 0; padding: 0 16px 6px 0; }
}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def apply_plotly_theme(fig: go.Figure, *, height: int | None = None, showlegend: bool | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        font=dict(family='"Helvetica Neue", Helvetica, "Segoe UI", Arial, sans-serif', color=INK, size=11),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=36, b=8),
        colorway=CATEGORICAL,
        hoverlabel=dict(bgcolor="white", bordercolor=BORDER, font=dict(color=INK, size=11)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10, color=MUTED),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    if height is not None:
        fig.update_layout(height=height)
    if showlegend is not None:
        fig.update_layout(showlegend=showlegend)
    fig.update_xaxes(
        showgrid=False, zeroline=False, linecolor=BORDER,
        tickfont=dict(color=MUTED, size=10), title_font=dict(color=MUTED, size=10),
    )
    fig.update_yaxes(
        showgrid=True, gridcolor="#EFEFEF", zeroline=False, linecolor=BORDER,
        tickfont=dict(color=MUTED, size=10), title_font=dict(color=MUTED, size=10),
    )
    return fig


def page_header(
    title: str,
    subtitle: str,
    *,
    eyebrow: str | None = None,
    chips: list[tuple[str, str]] | None = None,
) -> None:
    chip_html = ""
    if chips:
        chip_html = '<div class="cl-meta">' + "".join(
            f'<span class="cl-chip">{label} <strong>{value}</strong></span>' for label, value in chips
        ) + "</div>"
    eyebrow_html = f'<div class="cl-eyebrow">{eyebrow}</div>' if eyebrow else ""
    st.markdown(
        f"""<div class="cl-hero">
{eyebrow_html}
<h1>{title}</h1>
<p class="cl-sub">{subtitle}</p>
{chip_html}
</div>""",
        unsafe_allow_html=True,
    )
