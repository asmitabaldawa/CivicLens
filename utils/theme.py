"""Visual system for CivicLens: warm editorial dashboard theme.

Design language:
  * Warm canvas — parchment paper, dark ink, and restrained green accents.
  * Texturized — subtle grain/noise overlay and soft radial gradients for depth.
  * Dynamic — smooth transitions, gentle lift on hover, sliding tab indicators.
  * Vivid & sharp — crisp warm ink typography, saturated green accent,
    high-contrast buttons, clean hairline borders.
  * Minimal yet warm — square-ish corners with a 4px radius, no pill shapes,
    zero heavy shadows, generous breathing room.

Palette follows the supplied mutuals reference: paper, ink, muted rules,
green accents, and serif-led typography.
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

INK = "#1F1C14"
MUTED = "#7A7264"
FAINT = "#A8A08F"
BORDER = "#D6CDB6"
SOFT = "#EEE5D5"
SURFACE = "#F9F3E7"
CANVAS = "#F4EDE0"

PRIMARY = INK
PRIMARY_DARK = "#0F0D0C"
ACCENT = "#3E8D1E"
ACCENT_DARK = "#2E6A16"
POSITIVE = "#50784B"
NEGATIVE = "#B33927"
NEUTRAL = "#8C8278"

SENTIMENT_COLORS = {
    "positive": "#50784B",
    "neutral": "#8C8278",
    "negative": "#B33927",
}
EMOTION_COLORS = {
    "anger": "#B33927",
    "fear": "#5B5B5B",
    "frustration": "#8A6A4F",
    "hope": "#50784B",
    "joy": "#3E8D1E",
    "sadness": "#A8A08F",
    "surprise": "#D97706",
    "neutral": "#8C8278",
}
STANCE_COLORS = {
    "Support": "#50784B",
    "Positive": "#50784B",
    "Oppose": "#B33927",
    "Negative": "#B33927",
    "Concern": "#8A6A4F",
    "Neutral": "#8C8278",
}
CATEGORICAL = ["#1F1C14", "#3E8D1E", "#50784B", "#8A6A4F", "#8C8278", "#B33927", "#D97706", "#A8A08F"]
GRAY_RAMP = ["#1F1C14", "#4A4438", "#7A7264", "#A8A08F", "#CFC5B0", "#D6CDB6", "#EEE5D5"]

# Shared chart scales: warm charcoal-to-paper, plus green ramp.
INK_SCALE = [[0, "#EEE5D5"], [0.5, "#CFC5B0"], [1, "#1F1C14"]]
ACCENT_SCALE = [[0, "#E8F0E4"], [0.5, "#A9C994"], [1, "#3E8D1E"]]

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Serif+Text:ital@0;1&family=IBM+Plex+Mono:wght@400;500&display=swap');
:root {
  --cl-ink: #1F1C14;
  --cl-muted: #7A7264;
  --cl-faint: #A8A08F;
  --cl-border: #D6CDB6;
  --cl-rule: #D6CDB6;
  --cl-soft: #EEE5D5;
  --cl-surface: #F9F3E7;
  --cl-canvas: #F4EDE0;
  --cl-accent: #3E8D1E;
  --cl-accent-dark: #2E6A16;
  --cl-positive: #50784B;
  --cl-negative: #B33927;
  --cl-serif-display: 'DM Serif Display', 'Iowan Old Style', Georgia, serif;
  --cl-serif-body: 'DM Serif Text', 'Iowan Old Style', Georgia, serif;
  --cl-mono: 'IBM Plex Mono', ui-monospace, monospace;
}

html { -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility; }
html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: var(--cl-serif-body);
}
::selection { background: #3E8D1E; color: #FFFFFF; }
.stApp { background: var(--cl-canvas); }
.block-container, [data-testid="stMainBlockContainer"] {
  padding-top: 2.2rem;
  padding-bottom: 3.5rem;
  max-width: 1260px;
  background: var(--cl-canvas);
}

/* Subtle grain texture overlay for texturized feel on main container. */
.block-container, [data-testid="stMainBlockContainer"] {
  position: relative;
}
.block-container::before, [data-testid="stMainBlockContainer"]::before {
  content: "";
  position: absolute;
  inset: 0;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noiseFilter'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.65' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noiseFilter)' opacity='0.03'/%3E%3C/svg%3E");
  pointer-events: none;
  z-index: -1;
  opacity: 0.4;
}

/* Warm soft shadow for depth without heaviness. */
.cl-shadow {
  box-shadow: 0 1px 3px rgba(0,0,0,0.04), 0 4px 12px rgba(0,0,0,0.06);
}

[data-testid="stSidebar"] {
  background: var(--cl-surface);
  border-right: 1px solid var(--cl-border);
}
[data-testid="stSidebarContent"], [data-testid="stSidebar"] > div:first-child {
  background: transparent;
}
[data-testid="stSidebar"] .block-container { padding-top: 0.5rem; }
[data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }

/* Sidebar text inputs / selects / widgets - warm ink text on warm surface */
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea,
[data-testid="stSidebar"] select,
[data-testid="stSidebar"] [role="combobox"],
[data-testid="stSidebar"] [data-baseweb="input"] input,
[data-testid="stSidebar"] [data-baseweb="select"] div {
  color: var(--cl-ink) !important;
}
[data-testid="stSidebar"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-baseweb="select"] > div {
  background: var(--cl-surface) !important;
  color: var(--cl-ink) !important;
  border-color: var(--cl-border) !important;
}
[data-testid="stSidebar"] [data-baseweb="input"]::placeholder {
  color: var(--cl-faint) !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] span {
  color: var(--cl-ink) !important;
}

h1, h2, h3, h4, h5, h6 {
  color: var(--cl-ink) !important;
  font-family: var(--cl-serif-display);
  font-weight: 400;
  letter-spacing: -0.01em;
}
h1 { font-size: 2.3rem; line-height: 1.08; }
h2 { font-size: 1.6rem; line-height: 1.18; margin-top: 2.1rem; }
h3 { font-size: 1.1rem; line-height: 1.3; }
h4 { font-size: 0.98rem; }
p, li, label, span { color: var(--cl-ink); }
p { line-height: 1.72; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { font-size: 0.93rem; line-height: 1.72; }
[data-testid="stWidgetLabel"] p { font-size: 0.86rem; color: var(--cl-muted); }
a, a:visited {
  color: var(--cl-accent);
  text-decoration: underline;
  text-decoration-thickness: 1px;
  text-underline-offset: 3px;
}
a:hover { color: var(--cl-accent-dark); }
hr { border: 0; border-top: 1px solid var(--cl-border); margin: 1.5rem 0; }
code {
  background: #EEE5D5; color: #2E6A16; border-radius: 3px;
  padding: 1px 5px; font-size: 0.86em;
  font-family: var(--cl-mono);
  border: 1px solid var(--cl-border);
}
[data-testid="stCaptionContainer"], .stCaption { color: var(--cl-muted); }
[data-testid="stCaptionContainer"] p { color: var(--cl-muted); font-size: 0.82rem; line-height: 1.6; }

/* ---------------------------------------------------------------- masthead */
.cl-hero {
  background: linear-gradient(135deg, #F4EDE0 0%, #EEE5D5 100%);
  border: 0;
  border-bottom: 1px solid var(--cl-border);
  border-radius: 0;
  padding: 0 0 26px 0;
  margin: 0 0 34px 0;
  box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  position: relative;
}
.cl-hero::after {
  content: "";
  position: absolute;
  inset: 0;
  background: radial-gradient(600px 400px at 80% -10%, rgba(62,141,30,0.06), transparent 60%);
  pointer-events: none;
}
.cl-eyebrow {
  display: block;
  font-size: 10px; font-weight: 700; letter-spacing: 0.2em;
  text-transform: uppercase; color: var(--cl-accent);
  background: none; border: 0; border-radius: 0; padding: 0;
  margin: 0 0 16px 0;
}
.cl-hero h1 {
  font-family: var(--cl-serif-display);
  font-size: clamp(2rem, 3.6vw, 2.8rem);
  line-height: 1.06; margin: 0 0 16px 0; font-weight: 400;
  letter-spacing: -0.03em; max-width: 980px;
  position: relative; z-index: 1;
}
.cl-hero p.cl-sub {
  font-size: 0.96rem; color: var(--cl-muted); max-width: 820px;
  margin: 0; line-height: 1.78;
  position: relative; z-index: 1;
}
.cl-hero .cl-meta { display: flex; flex-wrap: wrap; margin-top: 22px; position: relative; z-index: 1; }
.cl-chip {
  display: inline-flex; align-items: baseline;
  background: var(--cl-surface); border: 1px solid var(--cl-border); border-radius: 3px;
  padding: 2px 12px; font-family: var(--cl-mono); font-size: 10px; font-weight: 600;
  letter-spacing: 0.08em; text-transform: uppercase; color: var(--cl-muted);
  transition: all 120ms ease;
}
.cl-chip:first-child { padding-left: 0; }
.cl-chip:hover { border-color: var(--cl-accent); color: var(--cl-accent); }
.cl-chip strong { color: var(--cl-ink); font-weight: 700; margin-left: 6px; letter-spacing: 0.04em; }

/* ---------------------------------------------------------------- sidebar */
.cl-brand {
  display: flex; align-items: center; gap: 10px;
  padding: 8px 0 22px 0; margin-bottom: 8px;
  border-bottom: 1px solid var(--cl-border);
}
.cl-logo {
  width: 24px; height: 24px; border-radius: 6px;
  display: flex; align-items: center; justify-content: center;
  background: var(--cl-accent); color: #FFFFFF;
  font-family: var(--cl-mono); font-weight: 700; font-size: 9px; letter-spacing: 0.04em;
  box-shadow: 0 2px 6px rgba(62,141,30,0.25);
}
.cl-brand-name { font-family: var(--cl-serif-display); font-size: 0.98rem; font-weight: 400; line-height: 1.1; letter-spacing: -0.02em; }
.cl-brand-tag {
  font-size: 9px; color: var(--cl-faint); letter-spacing: 0.16em;
  text-transform: uppercase; margin-top: 3px;
}
.cl-nav-label {
  font-size: 10px; font-weight: 700; letter-spacing: 0.2em;
  text-transform: uppercase; color: var(--cl-faint);
  margin: 24px 0 10px 0;
}
[data-testid="stSidebar"] .stButton > button {
  border-radius: 6px; border: 1px solid transparent; box-shadow: none;
  background: transparent; color: var(--cl-accent);
  font-weight: 600; font-size: 0.86rem;
  text-align: left; justify-content: flex-start;
  padding: 0.46rem 0.85rem; min-height: 2.2rem;
  transition: all 140ms ease;
}
[data-testid="stSidebar"] .stButton > button > div {
  justify-content: flex-start; width: 100%;
}
[data-testid="stSidebar"] .stButton > button p { text-align: left; width: 100%; }
[data-testid="stSidebar"] .stButton > button:hover {
  background: var(--cl-soft); color: var(--cl-ink); border-color: var(--cl-border);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: var(--cl-accent) !important; border-color: var(--cl-accent) !important;
  color: #FFFFFF !important; font-weight: 700;
  box-shadow: 0 2px 6px rgba(62,141,30,0.28);
}
[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
  background: var(--cl-accent-dark) !important; border-color: var(--cl-accent-dark) !important;
}
.cl-status { border-top: 1px solid var(--cl-border); padding-top: 10px; margin-top: 6px; }
.cl-status-row {
  display: flex; justify-content: space-between; gap: 10px;
  padding: 4px 0; font-size: 0.75rem;
}
.cl-status-row > span:first-child { color: var(--cl-faint); letter-spacing: 0.04em; }
.cl-status-row > span:last-child {
  color: var(--cl-ink); text-align: right; max-width: 148px;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.cl-status-row .is-muted { color: var(--cl-faint); }
.cl-status-row .is-live { color: var(--cl-positive); }

/* ---------------------------------------------------------------- fix black emotion-cache elements */
/* Global fix for black primary buttons (including .st-emotion-cache-3srf80) */
button[kind="primary"],
button[data-testid="stBaseButton-primary"],
.st-emotion-cache-3srf80,
.st-emotion-cache-3srf80 button,
button.st-emotion-cache-3srf80 {
  background: var(--cl-accent) !important;
  border-color: var(--cl-accent) !important;
  color: #FFFFFF !important;
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
.st-emotion-cache-3srf80:hover,
.st-emotion-cache-3srf80 button:hover {
  background: var(--cl-accent-dark) !important;
  border-color: var(--cl-accent-dark) !important;
  color: #FFFFFF !important;
}

/* Generic fix: any remaining black buttons/widgets should use surface color */
button,
[data-baseweb="button"] {
  background: var(--cl-surface) !important;
  border-color: var(--cl-border) !important;
  color: var(--cl-ink) !important;
}
button:hover,
[data-baseweb="button"]:hover {
  background: var(--cl-soft) !important;
  color: var(--cl-ink) !important;
  border-color: var(--cl-accent) !important;
}

/* ---------------------------------------------------------------- top bar */
.cl-top-bar {
  background: linear-gradient(135deg, #F4EDE0 0%, #EEE5D5 100%);
  border: 0;
  border-bottom: 1px solid var(--cl-border);
  border-radius: 0;
  padding: 10px 0 12px 0;
  margin: 0 0 22px 0;
  box-shadow: 0 1px 2px rgba(0,0,0,0.03);
  position: sticky;
  top: 0;
  z-index: 100;
}
.cl-top-bar-brand {
  display: flex; align-items: center; gap: 10px;
  padding: 0 0 10px 0;
  margin-bottom: 8px;
  border-bottom: 1px solid var(--cl-border);
}
.cl-top-bar-logo {
  width: 24px; height: 24px; border-radius: 6px;
  display: flex; align-items: center; justify-content: center;
  background: var(--cl-accent); color: #FFFFFF;
  font-family: var(--cl-mono); font-weight: 700; font-size: 9px; letter-spacing: 0.04em;
  box-shadow: 0 2px 6px rgba(62,141,30,0.25);
}
.cl-top-bar-name { font-family: var(--cl-serif-display); font-size: 1rem; font-weight: 400; line-height: 1.1; letter-spacing: -0.02em; }
.cl-top-bar-tag {
  font-family: var(--cl-mono); font-size: 9px; color: var(--cl-faint); letter-spacing: 0.16em;
  text-transform: uppercase; margin-top: 3px;
}
.cl-top-bar-nav {
  display: flex; gap: 6px; margin-bottom: 10px;
}
.cl-top-bar-nav .stButton > button {
  border-radius: 0; border: 0; border-bottom: 1px solid var(--cl-ink); box-shadow: none;
  background: transparent; color: var(--cl-muted);
  font-family: var(--cl-mono); font-weight: 500; font-size: 11px;
  letter-spacing: 0.18em; text-transform: uppercase;
  text-align: center; justify-content: center;
  padding: 8px 0; min-height: auto;
  transition: all 140ms ease;
}
.cl-top-bar-nav .stButton > button:hover {
  background: rgba(62,141,30,0.08); color: var(--cl-accent); border-bottom-color: var(--cl-accent);
}
.cl-top-bar-nav .stButton > button[kind="primary"] {
  background: rgba(62,141,30,0.10); border-color: var(--cl-accent);
  color: var(--cl-accent); font-weight: 600;
  box-shadow: 0 2px 6px rgba(62,141,30,0.28);
}
.cl-top-bar-nav .stButton > button[kind="primary"]:hover {
  background: rgba(62,141,30,0.16); border-color: var(--cl-accent-dark);
}
.cl-top-bar-controls {
  display: flex; gap: 6px;
}
.cl-top-bar-controls .stButton > button {
  border-radius: 6px; border: 1px solid transparent; box-shadow: none;
  background: transparent; color: #6B6259;
  font-weight: 600; font-size: 0.8rem;
  text-align: center; justify-content: center;
  padding: 0.4rem 0.65rem; min-height: 2.2rem;
  transition: all 140ms ease;
}
.cl-top-bar-controls .stButton > button:hover {
  background: var(--cl-soft); color: var(--cl-ink); border-color: var(--cl-border);
}

/* ---------------------------------------------------------------- button group (radio replacement) */
.cl-button-group-row,
.cl-button-group-col {
  display: flex;
  gap: 10px;
  margin-bottom: 14px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--cl-border);
}
.cl-button-group-col { flex-direction: column; align-items: flex-start; }
.cl-button-group-row .stButton > button,
.cl-button-group-col .stButton > button {
  border-radius: 0 !important;
  border: 0 !important;
  border-bottom: 2px solid transparent !important;
  background: transparent !important;
  color: var(--cl-muted) !important;
  box-shadow: none !important;
  font-family: var(--cl-mono) !important;
  font-size: 11px !important;
  letter-spacing: 0.14em !important;
  text-transform: uppercase !important;
  padding: 8px 0 !important;
  min-height: auto !important;
  text-align: center !important;
  justify-content: center !important;
}
.cl-button-group-row .stButton > button p,
.cl-button-group-col .stButton > button p {
  color: inherit !important;
  text-align: center !important;
}
.cl-button-group-row .stButton > button:hover,
.cl-button-group-col .stButton > button:hover {
  color: var(--cl-ink) !important;
  border-bottom-color: var(--cl-accent) !important;
  background: rgba(62, 141, 30, 0.08) !important;
}
.cl-button-group-row .stButton > button[kind="primary"],
.cl-button-group-col .stButton > button[kind="primary"] {
  color: var(--cl-accent) !important;
  border-bottom-color: var(--cl-accent) !important;
  background: rgba(62, 141, 30, 0.10) !important;
  font-weight: 500 !important;
}
.cl-button-group-row .stButton > button[kind="primary"]:hover,
.cl-button-group-col .stButton > button[kind="primary"]:hover {
  color: var(--cl-accent-dark) !important;
  border-bottom-color: var(--cl-accent-dark) !important;
  background: rgba(62, 141, 30, 0.16) !important;
}

/* ---------------------------------------------------------------- structure */
.cl-metric {
  border-top: 0;
  border-bottom: 1px solid var(--cl-rule);
  padding: 0.25rem 0 1rem;
}
.cl-metric-label {
  font-family: var(--cl-mono);
  font-size: 11px; font-weight: 400; letter-spacing: 0.18em;
  text-transform: uppercase; color: var(--cl-muted);
}
.cl-metric-value {
  font-family: var(--cl-serif-display);
  font-size: 2.9rem; font-weight: 800; letter-spacing: -0.01em;
  color: var(--cl-ink); line-height: 1.05; margin-top: 0.35rem;
}
.cl-metric-value.good { color: var(--cl-positive); }
.cl-metric-value.bad { color: var(--cl-negative); }
.cl-metric-sub { font-family: var(--cl-serif-body); font-style: italic; font-size: 0.85rem; color: var(--cl-muted); margin-top: 4px; line-height: 1.4; }

.cl-card {
  background: var(--cl-surface); border: 1px solid var(--cl-border);
  border-radius: 8px; padding: 18px 20px; box-shadow: none; height: 100%;
  transition: transform 180ms ease, box-shadow 180ms ease;
}
.cl-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 24px rgba(0,0,0,0.06), 0 1px 3px rgba(0,0,0,0.04);
}
.cl-card-texturized {
  background: linear-gradient(145deg, var(--cl-surface) 0%, var(--cl-soft) 100%);
}
.cl-section {
  display: flex; align-items: baseline; justify-content: space-between;
  gap: 16px; margin: 2rem 0 1rem 0;
  padding-top: 1rem; border-top: 1px solid var(--cl-ink); border-bottom: 1px solid var(--cl-rule);
}
.cl-section h3 { margin: 0; font-family: var(--cl-serif-display); font-style: italic; font-size: 1.5rem; font-weight: 400; letter-spacing: -0.005em; }
.cl-section > span {
  font-family: var(--cl-mono);
  color: var(--cl-muted); font-size: 11px; letter-spacing: 0.16em;
  text-transform: uppercase; text-align: right;
}

.cl-badge {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 3px 6px; border-radius: 999px;
  background: var(--cl-accent); color: var(--cl-canvas);
  font-family: var(--cl-mono); font-size: 10px; font-weight: 500;
  letter-spacing: 0.06em; text-transform: uppercase;
  transition: all 140ms ease;
}
.cl-badge.neutral { background: var(--cl-ink); color: var(--cl-canvas); }
.cl-badge.positive { background: var(--cl-positive); color: var(--cl-canvas); }
.cl-badge.negative { background: var(--cl-negative); color: var(--cl-canvas); }
.cl-badge.info { background: var(--cl-ink); color: var(--cl-canvas); }

.cl-note {
  border: 0; border-left: 3px solid var(--cl-accent);
  border-radius: 0; padding: 14px 18px;
  background: var(--cl-soft); color: var(--cl-muted);
  font-family: var(--cl-serif-body); font-style: italic; font-size: 0.85rem; line-height: 1.4;
}
.cl-note.warn { border-left-color: var(--cl-negative); background: var(--cl-soft); }
.cl-note.ok { border-left-color: var(--cl-positive); background: var(--cl-soft); }
.cl-note.danger { border-left-color: var(--cl-negative); background: var(--cl-soft); }
.cl-note strong { color: var(--cl-ink); font-style: normal; font-weight: 600; }

.cl-comment {
  background: transparent; border: 0; border-left: 1px solid var(--cl-border);
  border-radius: 0; padding: 4px 0 4px 18px; margin-bottom: 18px;
  font-family: var(--cl-serif-body); font-size: 0.9rem; line-height: 1.75; color: var(--cl-ink);
}
.cl-comment .cl-comment-meta {
  display: flex; flex-wrap: wrap; gap: 8px;
  font-family: var(--cl-mono); font-size: 10px; letter-spacing: 0.06em; color: var(--cl-muted); margin-top: 5px;
}
.cl-empty {
  text-align: left; padding: 44px 0;
  background: transparent; border: 0;
  border-top: 2px solid var(--cl-ink); border-bottom: 1px solid var(--cl-rule);
}
.cl-empty .cl-empty-icon { display: none; }
.cl-empty h3 { margin: 0 0 10px 0; font-family: var(--cl-serif-display); font-style: italic; font-size: 1.5rem; font-weight: 400; }
.cl-empty p { color: var(--cl-muted); max-width: 620px; margin: 0 0 22px 0; line-height: 1.55; }

/* Home: numbered index lists */
.cl-index { display: grid; grid-template-columns: 1fr 1fr; column-gap: 48px; }
.cl-index-item {
  display: grid; grid-template-columns: 34px 1fr; gap: 12px;
  border-top: 1px solid var(--cl-border); padding: 18px 0 22px 0;
  transition: background 140ms ease;
}
.cl-index-item:hover { background: var(--cl-soft); }
.cl-index-num { font-family: var(--cl-mono); font-size: 11px; font-weight: 500; letter-spacing: 0.18em; color: var(--cl-accent); padding-top: 3px; text-transform: uppercase; }
.cl-index-title { font-family: var(--cl-serif-display); font-size: 0.98rem; font-weight: 400; letter-spacing: -0.01em; color: var(--cl-ink); font-style: italic; }
.cl-index-text { color: var(--cl-muted); font-family: var(--cl-serif-body); font-size: 0.85rem; line-height: 1.55; margin: 5px 0 0 0; font-style: italic; }
.cl-steps { border-top: 2px solid var(--cl-ink); }
.cl-step {
  display: grid; grid-template-columns: 34px 1fr; gap: 12px;
  padding: 14px 0; border-bottom: 1px solid var(--cl-rule);
}
.cl-step-num { font-family: var(--cl-mono); font-size: 11px; font-weight: 500; letter-spacing: 0.18em; color: var(--cl-muted); padding-top: 3px; text-transform: uppercase; }
.cl-step-title { font-family: var(--cl-serif-display); font-size: 0.92rem; font-weight: 400; color: var(--cl-ink); font-style: italic; }
.cl-step-text { color: var(--cl-muted); font-family: var(--cl-serif-body); font-size: 0.82rem; line-height: 1.55; margin-top: 3px; font-style: italic; }

/* ---------------------------------------------------------------- controls */
.stTabs [data-baseweb="tab-list"] {
  gap: 30px; background: transparent; padding: 0;
  border: 0; border-bottom: 1px solid var(--cl-ink); border-radius: 0;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 0; padding: 10px 0; background: transparent;
  font-family: var(--cl-mono); font-weight: 500; font-size: 11px; color: var(--cl-muted);
  letter-spacing: 0.18em; text-transform: uppercase;
  transition: color 140ms ease;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--cl-accent); }
.stTabs [aria-selected="true"] { background: transparent !important; color: var(--cl-accent) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--cl-accent); height: 1px; border-radius: 0; }
.stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.4rem; }

div[data-testid="stMetric"] {
  background: transparent; border: 0; border-bottom: 1px solid var(--cl-rule);
  border-radius: 0; padding: 10px 0 0 0;
}
div[data-testid="stMetricLabel"] p {
  font-family: var(--cl-mono); color: var(--cl-muted); text-transform: uppercase;
  letter-spacing: 0.18em; font-size: 11px; font-weight: 400;
}
div[data-testid="stMetricValue"] { font-family: var(--cl-serif-display); font-weight: 800; letter-spacing: -0.01em; }

div[data-testid="stDataFrame"] {
  border-radius: 0; overflow: hidden; border: 1px solid var(--cl-rule);
  background: var(--cl-surface) !important;
}
[data-testid="stDataFrame"] > div,
[data-testid="stDataFrame"] iframe,
[data-testid="stDataEditor"] > div,
[data-testid="stDataEditor"] iframe {
  background: var(--cl-surface) !important;
  color: var(--cl-ink) !important;
  border: 0 !important;
}
[data-testid="stDataFrame"] [role="grid"],
[data-testid="stDataEditor"] [role="grid"] {
  background: var(--cl-surface) !important;
  color: var(--cl-ink) !important;
  font-family: var(--cl-serif-body) !important;
}
[data-testid="stDataFrame"] [role="columnheader"],
[data-testid="stDataEditor"] [role="columnheader"] {
  background: var(--cl-ink) !important;
  color: var(--cl-canvas) !important;
  font-family: var(--cl-mono) !important;
  font-size: 10px !important;
  letter-spacing: .12em !important;
  text-transform: uppercase !important;
}
[data-testid="stDataFrame"] [role="gridcell"],
[data-testid="stDataEditor"] [role="gridcell"] {
  background: var(--cl-surface) !important;
  color: var(--cl-ink) !important;
  border-color: var(--cl-border) !important;
}
[data-testid="stDataFrame"] [role="gridcell"]:hover,
[data-testid="stDataEditor"] [role="gridcell"]:hover {
  background: var(--cl-soft) !important;
}
[data-testid="stExpander"] {
  background: var(--cl-surface); border: 1px solid var(--cl-rule); border-radius: 0;
}
[data-testid="stExpander"] summary { font-family: var(--cl-mono); font-weight: 500; font-size: 11px; padding: 3px 0; letter-spacing: 0.18em; text-transform: uppercase; }
div[data-testid="stForm"] {
  border: 1px solid var(--cl-rule); border-radius: 0; padding: 1.6rem 1.6rem 1rem 1.6rem;
  background: var(--cl-surface);
}
[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 1.4rem; }

.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius: 0; border: 1px solid var(--cl-ink);
  background: var(--cl-surface); color: var(--cl-ink);
  font-family: var(--cl-mono); font-weight: 500; font-size: 11px; letter-spacing: 0.06em;
  padding: 0.46rem 1.15rem; min-height: 2.35rem; box-shadow: 0 1px 2px rgba(0,0,0,0.04);
  transition: all 150ms ease;
}
.stButton > button p, .stDownloadButton > button p, .stFormSubmitButton > button p,
.stButton > button span, .stDownloadButton > button span, .stFormSubmitButton > button span {
  color: inherit; margin: 0;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
  background: var(--cl-ink); color: var(--cl-canvas); border-color: var(--cl-ink);
}
.stButton > button:focus:not(:active), .stDownloadButton > button:focus:not(:active),
.stFormSubmitButton > button:focus:not(:active) {
  border-color: var(--cl-accent); box-shadow: 0 0 0 1px var(--cl-accent); color: var(--cl-ink);
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
  background: var(--cl-accent); color: #FFFFFF; border-color: var(--cl-accent);
  box-shadow: 0 2px 6px rgba(62,141,30,0.3);
}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
  background: var(--cl-accent-dark); border-color: var(--cl-accent-dark);
}
.stButton > button[kind="primary"]:focus:not(:active),
.stDownloadButton > button[kind="primary"]:focus:not(:active),
.stFormSubmitButton > button[kind="primary"]:focus:not(:active) {
  background: var(--cl-accent); color: #FFFFFF; box-shadow: 0 0 0 1px var(--cl-accent);
}
.stButton > button:disabled, .stDownloadButton > button:disabled,
.stFormSubmitButton > button:disabled { opacity: 0.45; background: var(--cl-soft); color: var(--cl-muted); }

/* React Aria widgets (current Streamlit) plus legacy BaseWeb selectors. */
[data-testid="stTextInputRootElement"],
[data-testid="stNumberInputContainer"],
[data-testid="stTextAreaRootElement"],
[data-testid="stDateInput"] [role="group"],
[data-testid="stSelectbox"] [role="group"],
[data-testid="stMultiSelect"] [role="group"],
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
  border-radius: 0 !important; background: var(--cl-surface) !important;
  border: 1px solid var(--cl-border) !important; box-shadow: none !important;
  transition: border-color 140ms ease, box-shadow 140ms ease;
}
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within,
[data-testid="stDateInput"] [role="group"]:focus-within,
[data-testid="stSelectbox"] [role="group"]:focus-within,
[data-testid="stMultiSelect"] [role="group"]:focus-within,
[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within,
[data-baseweb="select"] > div:focus-within {
  border-color: var(--cl-accent) !important; box-shadow: 0 0 0 1px var(--cl-accent) !important;
}
[data-testid="stNumberInputContainer"] button { border-radius: 0 !important; background: transparent !important; }
[data-testid="stMultiSelect"] [data-tag] {
  border-radius: 0 !important; background: var(--cl-soft) !important;
  border: 1px solid var(--cl-border) !important; color: var(--cl-ink) !important;
}
[data-testid="stMultiSelect"] [data-tag] span,
[data-testid="stMultiSelect"] [data-tag] button { color: var(--cl-ink) !important; }
[data-testid="stMultiSelect"] [data-tag] button:hover { color: var(--cl-accent) !important; }
[data-testid="stCheckbox"] label > div:first-of-type { border-radius: 0 !important; }
button[data-testid^="stBaseButton"] { border-radius: 0; }
input, textarea { font-family: var(--cl-serif-body); font-size: 0.91rem !important; color: var(--cl-ink) !important; }
[data-testid="stVerticalBlock"] { gap: 1rem; }
[data-testid="stHorizontalBlock"] { gap: 1.2rem; }
[role="listbox"],
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
[data-baseweb="menu"] ul,
[data-testid="stPopover"] > div {
  border-radius: 0 !important;
  background: var(--cl-surface) !important;
  border: 1px solid var(--cl-border) !important;
  box-shadow: 0 8px 24px rgba(31,28,20,.12) !important;
  color: var(--cl-ink) !important;
}
[role="listbox"] [role="option"],
[data-baseweb="menu"] li,
[data-baseweb="menu"] [role="menuitem"] {
  background: var(--cl-surface) !important;
  color: var(--cl-ink) !important;
  font-family: var(--cl-serif-body) !important;
  border-bottom: 1px solid transparent;
}
[role="listbox"] [role="option"]:hover,
[data-baseweb="menu"] li:hover,
[data-baseweb="menu"] [role="menuitem"]:hover,
[role="listbox"] [role="option"][aria-selected="true"] {
  background: rgba(62,141,30,.10) !important;
  color: var(--cl-accent) !important;
  border-bottom-color: var(--cl-border);
}
[data-testid="stFileUploaderDropzone"] {
  background: var(--cl-canvas); border: 2px dashed var(--cl-border); border-radius: 0;
  transition: all 150ms ease;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--cl-accent); background: var(--cl-soft); }

[data-testid="stProgress"] [role="progressbar"] { background: var(--cl-border) !important; border-radius: 0 !important; }
[data-testid="stProgress"] [role="progressbar"] > div { background: var(--cl-accent) !important; border-radius: 0 !important; }
[data-testid="stAlert"] {
  border-radius: 0; background: var(--cl-soft);
  border: 1px solid var(--cl-border); border-left: 3px solid var(--cl-ink);
  color: var(--cl-ink);
}
[data-testid="stAlertContainer"] {
  background: transparent !important; border-radius: 0 !important;
  padding: 14px 18px !important; color: var(--cl-ink) !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlertContentError"],
[data-testid="stAlertContentWarning"],
[data-testid="stAlertContentSuccess"],
[data-testid="stAlertContentInfo"] { color: var(--cl-ink) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) { border-left-color: var(--cl-negative); }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) { border-left-color: var(--cl-accent-dark); }
[data-testid="stToast"], .stToast {
  border-radius: 0; background: var(--cl-surface);
  border: 1px solid var(--cl-ink); box-shadow: 0 8px 24px rgba(0,0,0,0.12);
}
[data-testid="stFileUploaderDropzone"] button {
  border-radius: 0; border: 1px solid var(--cl-ink);
  background: var(--cl-surface); color: var(--cl-ink);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

/* ---------------------------------------------------------------- reference theme override */
html, body, .stApp, [class*="css"], button, input, textarea, select {
  font-family: var(--cl-serif-body);
}
.stApp, .main, [data-testid="stAppViewContainer"],
.block-container, [data-testid="stMainBlockContainer"] {
  background: var(--cl-canvas) !important;
  color: var(--cl-ink);
}
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1400px;
  padding: 1.35rem 2.25rem 3rem;
}
h1, h2, h3, h4, h5, h6 {
  color: var(--cl-ink) !important;
  font-family: var(--cl-serif-display);
  font-weight: 400;
  letter-spacing: -0.01em;
}
h1 { font-size: clamp(2rem, 3.6vw, 2.8rem); }
h2 { font-size: 1.7rem; }
h3 { font-size: 1.35rem; }
p, li, label, [data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li { color: var(--cl-ink); }
[data-testid="stCaptionContainer"], .stCaption { color: var(--cl-muted) !important; }

/* The top row follows the reference ticker: mono labels, ruled controls. */
.cl-top-nav-label {
  color: var(--cl-muted);
  font-family: var(--cl-mono);
  font-size: 10px;
  letter-spacing: .18em;
  line-height: 1;
  margin: 2px 0 7px;
  text-transform: uppercase;
}
.cl-top-nav-label::before { content: ""; margin-right: 0; }
.cl-top-nav-label + [data-testid="stButton"] > button {
  border-radius: 0 !important;
  border: 0 !important;
  border-bottom: 1px solid var(--cl-ink) !important;
  background: transparent !important;
  color: var(--cl-muted) !important;
  box-shadow: none !important;
  font: 11px/1 var(--cl-mono) !important;
  letter-spacing: .14em;
  text-transform: uppercase;
}
.cl-top-nav-label + [data-testid="stButton"] > button:hover,
.cl-top-nav-label + [data-testid="stButton"] > button[kind="primary"] {
  background: rgba(62,141,30,.10) !important;
  border-bottom-color: var(--cl-accent) !important;
  color: var(--cl-accent) !important;
}
[data-testid="stHorizontalBlock"] > div:has(.cl-top-nav-label) .stButton > button {
  border-radius: 0 !important;
  border: 0 !important;
  border-bottom: 1px solid var(--cl-ink) !important;
  background: transparent !important;
  color: var(--cl-muted) !important;
  box-shadow: none !important;
  font-family: var(--cl-mono) !important;
  font-size: 11px !important;
  letter-spacing: .14em !important;
  text-transform: uppercase !important;
}
[data-testid="stHorizontalBlock"] > div:has(.cl-top-nav-label) .stButton > button:hover,
[data-testid="stHorizontalBlock"] > div:has(.cl-top-nav-label) .stButton > button[kind="primary"] {
  background: rgba(62,141,30,.10) !important;
  border-bottom-color: var(--cl-accent) !important;
  color: var(--cl-accent) !important;
}

.cl-hero {
  background: transparent;
  border-bottom: 1px solid var(--cl-ink);
  padding: 0 0 1.35rem;
  margin-bottom: 2rem;
  box-shadow: none;
}
.cl-hero h1 { font-family: var(--cl-serif-display); font-style: italic; font-weight: 400; }
.cl-hero p.cl-sub, .cl-metric-sub, .cl-index-text, .cl-step-text,
.cl-comment, .cl-note { font-family: var(--cl-serif-body); }
.cl-eyebrow, .cl-metric-label, .cl-section > span, .cl-nav-label,
.cl-badge, .cl-comment-meta, .cl-status-row, .cl-chip {
  font-family: var(--cl-mono);
}
.cl-section {
  border-top-color: var(--cl-ink);
  border-bottom: 1px solid var(--cl-border);
  padding: 1rem 0 1.1rem;
  margin-top: 2rem;
}
.cl-section h3 { font-family: var(--cl-serif-display); font-style: italic; font-size: 1.45rem; font-weight: 400; }
.cl-metric {
  border-top: 0;
  border-bottom: 1px solid var(--cl-border);
  padding: .25rem 0 1rem;
}
.cl-metric-label { letter-spacing: .16em; font-weight: 400; }
.cl-metric-value { font: 400 2.9rem/1.05 var(--cl-serif-display); margin-top: .35rem; }
.cl-card, div[data-testid="stMetric"], [data-testid="stExpander"], div[data-testid="stForm"] {
  background: var(--cl-surface) !important;
  border-color: var(--cl-border) !important;
  border-radius: 0 !important;
  box-shadow: none !important;
}
.cl-card:hover { transform: none; box-shadow: none; }

/* Keep data-heavy controls legible on the paper canvas. */
input, textarea, [data-baseweb="select"] > div, [data-baseweb="input"] {
  background: var(--cl-surface) !important;
  color: var(--cl-ink) !important;
  border-color: var(--cl-border) !important;
  border-radius: 0 !important;
}
[data-testid="stSidebar"] { background: var(--cl-surface); border-right-color: var(--cl-ink); }

/* Selected and primary controls use an accent outline, never a filled block. */
button[kind="primary"],
button[data-testid="stBaseButton-primary"],
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
  background: var(--cl-surface) !important;
  color: var(--cl-accent) !important;
  border: 1px solid var(--cl-accent) !important;
  box-shadow: none !important;
}
button[kind="primary"] p,
button[kind="primary"] span,
.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span,
.stDownloadButton > button[kind="primary"] p,
.stDownloadButton > button[kind="primary"] span,
.stFormSubmitButton > button[kind="primary"] p,
.stFormSubmitButton > button[kind="primary"] span {
  color: var(--cl-accent) !important;
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
  background: var(--cl-soft) !important;
  color: var(--cl-accent-dark) !important;
  border-color: var(--cl-accent-dark) !important;
  box-shadow: none !important;
}
.cl-top-nav-label + [data-testid="stButton"] > button[kind="primary"],
[data-testid="stHorizontalBlock"] > div:has(.cl-top-nav-label) .stButton > button[kind="primary"],
.cl-button-group-row .stButton > button[kind="primary"],
.cl-button-group-col .stButton > button[kind="primary"] {
  background: transparent !important;
  color: var(--cl-accent) !important;
  border-color: var(--cl-accent) !important;
  box-shadow: none !important;
}

/* Typography for Streamlit's newer heading/action wrappers. */
[data-testid="stHeadingWithActionElements"],
[data-testid="stHeadingWithActionElements"] h1,
[data-testid="stHeadingWithActionElements"] h2,
[data-testid="stHeadingWithActionElements"] h3,
[data-testid="stHeadingWithActionElements"] h4,
[data-testid="stHeadingWithActionElements"] h5,
[data-testid="stHeadingWithActionElements"] h6 {
  font-family: var(--cl-serif-display) !important;
  color: var(--cl-ink) !important;
}
[data-testid="stHeadingWithActionElements"] h1,
[data-testid="stHeadingWithActionElements"] h2,
[data-testid="stHeadingWithActionElements"] h3 {
  font-style: italic;
  font-weight: 400 !important;
}
[data-testid="stHeadingWithActionElements"] button {
  color: var(--cl-accent) !important;
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
}

/* Reference-style help/tooltips: paper surface, ink copy, mono metadata. */
[role="tooltip"],
[data-baseweb="tooltip"],
[data-testid="stTooltipContent"],
.stTooltipContent {
  background: var(--cl-surface) !important;
  color: var(--cl-ink) !important;
  border: 1px solid var(--cl-ink) !important;
  border-radius: 0 !important;
  box-shadow: 4px 4px 0 rgba(31,28,20,.12) !important;
  font-family: var(--cl-serif-body) !important;
  font-size: 13px !important;
  line-height: 1.45 !important;
}
[role="tooltip"] *,
[data-baseweb="tooltip"] *,
[data-testid="stTooltipContent"] *,
.stTooltipContent * {
  color: var(--cl-ink) !important;
  font-family: inherit !important;
}

/* Expanders become quiet ruled panels rather than rounded cards. */
[data-testid="stExpander"] {
  background: transparent !important;
  border: 0 !important;
  border-top: 1px solid var(--cl-ink) !important;
  border-bottom: 1px solid var(--cl-border) !important;
  border-radius: 0 !important;
  margin: 12px 0 !important;
}
[data-testid="stExpander"] details,
[data-testid="stExpander"] > div,
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
  background: var(--cl-canvas) !important;
}
[data-testid="stExpander"] summary {
  padding: 13px 0 !important;
  color: var(--cl-ink) !important;
  font-family: var(--cl-mono) !important;
  font-size: 11px !important;
  font-weight: 500 !important;
  letter-spacing: .16em !important;
  text-transform: uppercase !important;
}
[data-testid="stExpander"] summary:hover { color: var(--cl-accent) !important; }
[data-testid="stExpander"] [data-testid="stExpanderDetails"] {
  padding: 0 0 16px !important;
  color: var(--cl-ink) !important;
  font-family: var(--cl-serif-body) !important;
}
[data-testid="stExpander"] [data-testid="stExpanderDetails"] p,
[data-testid="stExpander"] [data-testid="stExpanderDetails"] li,
[data-testid="stExpander"] [data-testid="stExpanderDetails"] span {
  color: var(--cl-ink) !important;
  background: transparent !important;
}

/* Section menus: compact editorial dropdowns for all nested destinations. */
[data-testid="stSelectbox"] {
  border-bottom: 1px solid var(--cl-ink);
  padding-bottom: 7px;
  margin-bottom: 8px;
}
[data-testid="stSelectbox"] [data-testid="stWidgetLabel"] p {
  font-family: var(--cl-mono) !important;
  color: var(--cl-muted) !important;
  font-size: 10px !important;
  letter-spacing: 0.18em !important;
  text-transform: uppercase !important;
  margin-bottom: 5px !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  border: 0 !important;
  border-radius: 0 !important;
  background: transparent !important;
  color: var(--cl-ink) !important;
  font-family: var(--cl-serif-display) !important;
  font-size: 0.92rem !important;
  padding-left: 0 !important;
  min-height: 2rem !important;
}

/* Compact public navigation and quiet footer actions. */
[data-testid="stHorizontalBlock"] .stButton > button {
  min-height: 2rem !important;
  padding: .2rem .45rem !important;
  font-size: .78rem !important;
}
.cl-footer-rule { border-top: 1px solid var(--cl-border); margin: 2rem 0 .45rem; }
.cl-footer-rule ~ [data-testid="stHorizontalBlock"] .stButton > button {
  border: 0 !important;
  background: transparent !important;
  color: var(--cl-muted) !important;
  box-shadow: none !important;
  font-size: .76rem !important;
}
.cl-footer-rule ~ [data-testid="stHorizontalBlock"] .stButton > button:hover {
  color: var(--cl-accent) !important;
}

/* Keep the public top bar on one visual system. */
.st-key-topbar [data-testid="stHorizontalBlock"] {
  align-items: end !important;
  gap: .45rem !important;
}
.st-key-topbar [data-testid="stButton"] > button {
  width: 100% !important;
  height: 2.25rem !important;
  min-height: 2.25rem !important;
  max-height: 2.25rem !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  padding: .25rem .45rem !important;
  border: 1px solid var(--cl-ink) !important;
  border-radius: 0 !important;
  background: var(--cl-surface) !important;
  color: #000000 !important;
  font: 11px/1 var(--cl-mono) !important;
  letter-spacing: .04em !important;
  white-space: nowrap !important;
  box-shadow: none !important;
}
.st-key-topbar [data-testid="stButton"] > button:hover,
.st-key-topbar [data-testid="stButton"] > button:focus {
  background: var(--cl-ink) !important;
  color: var(--cl-canvas) !important;
  border-color: var(--cl-ink) !important;
}
.st-key-topbar [data-testid="stSelectbox"] {
  margin: 0 !important;
  padding: 0 !important;
  border: 0 !important;
  min-height: 2.25rem !important;
  max-height: 2.25rem !important;
}
.st-key-topbar [data-testid="stSelectbox"] [data-baseweb="select"] > div {
  height: 2.25rem !important;
  min-height: 2.25rem !important;
  max-height: 2.25rem !important;
  padding: 0 .45rem !important;
  border: 1px solid var(--cl-ink) !important;
  background: var(--cl-surface) !important;
  color: #000000 !important;
  font: 11px/1 var(--cl-mono) !important;
  letter-spacing: .04em !important;
}
.st-key-topbar [data-testid="stSelectbox"] [data-baseweb="select"] {
  width: 100% !important;
}
.st-key-topbar [data-testid="stSelectbox"] [data-baseweb="select"] span,
.st-key-topbar [data-testid="stSelectbox"] [data-baseweb="select"] p,
.st-key-topbar [data-testid="stSelectbox"] svg { color: #000000 !important; }
.st-key-topbar [data-testid="stSelectbox"] > div { padding: 0 !important; margin: 0 !important; }
.st-key-topbar [data-testid="stHorizontalBlock"] > div:nth-child(5) .stButton > button,
.st-key-topbar [data-testid="stHorizontalBlock"] > div:nth-child(6) .stButton > button {
  width: 2.25rem !important;
  min-width: 2.25rem !important;
  padding: .25rem 0 !important;
  font-size: 1.05rem !important;
  letter-spacing: 0 !important;
}
.st-key-topbar [data-testid="stHorizontalBlock"] > div:nth-child(6) .stButton > button {
  background: #000000 !important;
  color: #ffffff !important;
  border-color: #000000 !important;
  border-radius: 4px !important;
}
.st-key-topbar [data-testid="stHorizontalBlock"] > div:nth-child(6) .stButton > button:hover,
.st-key-topbar [data-testid="stHorizontalBlock"] > div:nth-child(6) .stButton > button:focus {
  background: var(--cl-accent) !important;
  color: #ffffff !important;
  border-color: var(--cl-accent) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover,
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
  background: rgba(62,141,30,.08) !important;
  box-shadow: none !important;
}
[data-testid="stSelectbox"] svg { color: var(--cl-accent) !important; }
[role="listbox"] [role="option"] {
  font-family: var(--cl-serif-body) !important;
  color: var(--cl-ink) !important;
  background: var(--cl-surface) !important;
}
[role="listbox"] [role="option"][aria-selected="true"] {
  color: var(--cl-accent) !important;
  background: rgba(62,141,30,.10) !important;
}

/* Final active-state rule: accent outlines only, with paper showing through. */
button[kind="primary"],
button[data-testid="stBaseButton-primary"],
.stButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
  background: var(--cl-surface) !important;
  color: var(--cl-accent) !important;
  border: 1px solid var(--cl-accent) !important;
  box-shadow: none !important;
}
button[kind="primary"] p,
button[kind="primary"] span,
.stButton > button[kind="primary"] p,
.stButton > button[kind="primary"] span,
.stDownloadButton > button[kind="primary"] p,
.stDownloadButton > button[kind="primary"] span,
.stFormSubmitButton > button[kind="primary"] p,
.stFormSubmitButton > button[kind="primary"] span {
  color: var(--cl-accent) !important;
}
button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
.stButton > button[kind="primary"]:hover,
.stDownloadButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
  background: var(--cl-soft) !important;
  color: var(--cl-accent-dark) !important;
  border-color: var(--cl-accent-dark) !important;
}
.cl-top-nav-label + [data-testid="stButton"] > button[kind="primary"],
[data-testid="stHorizontalBlock"] > div:has(.cl-top-nav-label) .stButton > button[kind="primary"],
.cl-button-group-row .stButton > button[kind="primary"],
.cl-button-group-col .stButton > button[kind="primary"] {
  background: transparent !important;
  color: var(--cl-accent) !important;
  border-color: var(--cl-accent) !important;
  box-shadow: none !important;
}

/* More of the reference's page rhythm: ruled top edge, paper scrollbar, no chrome. */
[data-testid="stMainBlockContainer"] { border-top: 1px solid var(--cl-ink); }
::-webkit-scrollbar { width: 9px; height: 9px; }
::-webkit-scrollbar-track { background: var(--cl-canvas); }
::-webkit-scrollbar-thumb { background: var(--cl-border); border: 2px solid var(--cl-canvas); }
::-webkit-scrollbar-thumb:hover { background: var(--cl-muted); }

@media (max-width: 900px) {
  .block-container, [data-testid="stMainBlockContainer"] { padding-left: 1rem; padding-right: 1rem; }
  .cl-hero h1 { font-size: 1.95rem; }
  .cl-index { grid-template-columns: 1fr; }
  .cl-chip { border-left: 0; padding: 0 14px 6px 0; }
}
</style>
"""

def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def apply_plotly_theme(fig: go.Figure, *, height: int | None = None, showlegend: bool | None = None) -> go.Figure:
    fig.update_layout(
        font=dict(family="'DM Serif Text', 'Iowan Old Style', Georgia, serif", color=INK, size=11),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=6, r=6, t=34, b=6),
        colorway=CATEGORICAL,
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=BORDER, font=dict(color=INK, size=11)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(family="'IBM Plex Mono', ui-monospace, monospace", size=10, color=MUTED),
            bgcolor="rgba(249,243,231,0.8)",
            bordercolor=BORDER,
            borderwidth=1,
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
        showgrid=True, gridcolor="#EEE5D5", zeroline=False, linecolor=BORDER,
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
