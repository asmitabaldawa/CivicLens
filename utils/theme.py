"""Visual system for CivicLens: warm, minimal, texturized dark-ready theme.

Design language:
  * Warm canvas — soft off-white (#FAF8F5) that feels inviting, not clinical.
  * Texturized — subtle grain/noise overlay and soft radial gradients for depth.
  * Dynamic — smooth transitions, gentle lift on hover, sliding tab indicators.
  * Vivid & sharp — crisp warm ink typography, saturated terracotta accent,
    high-contrast buttons, clean hairline borders.
  * Minimal yet warm — square-ish corners with a 4px radius, no pill shapes,
    zero heavy shadows, generous breathing room.

Palette:
  CANVAS   #FAF8F5  - warm off-white background
  SURFACE  #FFFFFF  - white cards and panels
  INK      #1C1917  - deep warm charcoal text
  MUTED    #7A7269  - secondary text
  FAINT    #A8A097  - tertiary text/captions
  BORDER   #E7DFD8  - soft warm hairlines
  SOFT     #F2EDE6  - subtle surface variant
  ACCENT   #C46A2A  - warm terracotta for primary actions
  ACCENT_DARK #A55228
  POSITIVE #2E7D5B  - warm green
  NEGATIVE #B3402F  - warm red-brown for attention
  NEUTRAL  #8C8278  - warm gray
"""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

INK = "#1C1917"
MUTED = "#7A7269"
FAINT = "#A8A097"
BORDER = "#E7DFD8"
SOFT = "#F2EDE6"
SURFACE = "#FFFFFF"
CANVAS = "#FAF8F5"

PRIMARY = INK
PRIMARY_DARK = "#0F0D0C"
ACCENT = "#C46A2A"
ACCENT_DARK = "#A55228"
POSITIVE = "#2E7D5B"
NEGATIVE = "#B3402F"
NEUTRAL = "#8C8278"

SENTIMENT_COLORS = {
    "positive": "#2E7D5B",
    "neutral": "#8C8278",
    "negative": "#B3402F",
}
EMOTION_COLORS = {
    "anger": "#B3402F",
    "fear": "#5B5B5B",
    "frustration": "#8A6A4F",
    "hope": "#2E7D5B",
    "joy": "#C46A2A",
    "sadness": "#A8A097",
    "surprise": "#D97706",
    "neutral": "#8C8278",
}
STANCE_COLORS = {
    "Support": "#2E7D5B",
    "Positive": "#2E7D5B",
    "Oppose": "#B3402F",
    "Negative": "#B3402F",
    "Concern": "#8A6A4F",
    "Neutral": "#8C8278",
}
CATEGORICAL = ["#1C1917", "#C46A2A", "#2E7D5B", "#8A6A4F", "#8C8278", "#B3402F", "#D97706", "#A8A097"]
GRAY_RAMP = ["#1C1917", "#4A4440", "#7A7269", "#A8A097", "#CFC6BC", "#E7DFD8", "#F2EDE6"]

# Shared chart scales: warm charcoal-to-terracotta, plus warm green ramp.
INK_SCALE = [[0, "#F2EDE6"], [0.5, "#CFC6BC"], [1, "#1C1917"]]
ACCENT_SCALE = [[0, "#F7EFE7"], [0.5, "#E3B98C"], [1, "#C46A2A"]]

_CSS = """
<style>
:root {
  --cl-ink: #1C1917;
  --cl-muted: #7A7269;
  --cl-faint: #A8A097;
  --cl-border: #E7DFD8;
  --cl-soft: #F2EDE6;
  --cl-surface: #FFFFFF;
  --cl-canvas: #FAF8F5;
  --cl-accent: #C46A2A;
  --cl-accent-dark: #A55228;
  --cl-positive: #2E7D5B;
  --cl-negative: #B3402F;
}

html { -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility; }
html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: "Inter", "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif;
}
::selection { background: #C46A2A; color: #FFFFFF; }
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
  background: #FFFFFF;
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
  background: #FFFFFF !important;
  color: var(--cl-ink) !important;
  border-color: var(--cl-border) !important;
}
[data-testid="stSidebar"] [data-baseweb="input"]::placeholder {
  color: var(--cl-faint) !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] span {
  color: var(--cl-ink) !important;
}

h1, h2, h3, h4, h5 {
  color: var(--cl-ink);
  font-weight: 600;
  letter-spacing: -0.02em;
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
  background: #F2EDE6; color: #A55228; border-radius: 3px;
  padding: 1px 5px; font-size: 0.86em;
  font-family: "SFMono-Regular", Consolas, "Liberation Mono", monospace;
  border: 1px solid #E7DFD8;
}
[data-testid="stCaptionContainer"], .stCaption { color: var(--cl-muted); }
[data-testid="stCaptionContainer"] p { color: var(--cl-muted); font-size: 0.82rem; line-height: 1.6; }

/* ---------------------------------------------------------------- masthead */
.cl-hero {
  background: linear-gradient(135deg, #FAF8F5 0%, #F2EDE6 100%);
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
  background: radial-gradient(600px 400px at 80% -10%, rgba(196,106,42,0.06), transparent 60%);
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
  font-size: clamp(2rem, 3.6vw, 2.8rem);
  line-height: 1.06; margin: 0 0 16px 0; font-weight: 600;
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
  background: #FFFFFF; border: 1px solid var(--cl-border); border-radius: 3px;
  padding: 2px 12px; font-size: 10px; font-weight: 600;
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
  font-weight: 700; font-size: 9px; letter-spacing: 0.04em;
  box-shadow: 0 2px 6px rgba(196,106,42,0.25);
}
.cl-brand-name { font-size: 0.98rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.02em; }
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
  background: var(--cl-soft); color: var(--cl-ink); border-color: #D8CFBE;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
  background: var(--cl-accent) !important; border-color: var(--cl-accent) !important;
  color: #FFFFFF !important; font-weight: 700;
  box-shadow: 0 2px 6px rgba(196,106,42,0.28);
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
  background: linear-gradient(135deg, #FAF8F5 0%, #F2EDE6 100%);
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
  font-weight: 700; font-size: 9px; letter-spacing: 0.04em;
  box-shadow: 0 2px 6px rgba(196,106,42,0.25);
}
.cl-top-bar-name { font-size: 1rem; font-weight: 700; line-height: 1.1; letter-spacing: -0.02em; }
.cl-top-bar-tag {
  font-size: 9px; color: var(--cl-faint); letter-spacing: 0.16em;
  text-transform: uppercase; margin-top: 3px;
}
.cl-top-bar-nav {
  display: flex; gap: 6px; margin-bottom: 10px;
}
.cl-top-bar-nav .stButton > button {
  border-radius: 6px; border: 1px solid transparent; box-shadow: none;
  background: transparent; color: #6B6259;
  font-weight: 600; font-size: 0.82rem;
  text-align: center; justify-content: center;
  padding: 0.4rem 0.65rem; min-height: 2.2rem;
  transition: all 140ms ease;
}
.cl-top-bar-nav .stButton > button:hover {
  background: var(--cl-soft); color: var(--cl-ink); border-color: #D8CFBE;
}
.cl-top-bar-nav .stButton > button[kind="primary"] {
  background: var(--cl-accent); border-color: var(--cl-accent);
  color: #FFFFFF; font-weight: 700;
  box-shadow: 0 2px 6px rgba(196,106,42,0.28);
}
.cl-top-bar-nav .stButton > button[kind="primary"]:hover {
  background: var(--cl-accent-dark); border-color: var(--cl-accent-dark);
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
  background: var(--cl-soft); color: var(--cl-ink); border-color: #D8CFBE;
}

/* ---------------------------------------------------------------- structure */
.cl-metric {
  border-top: 3px solid var(--cl-accent);
  padding-top: 14px; height: 100%;
}
.cl-metric-label {
  font-size: 10px; font-weight: 700; letter-spacing: 0.14em;
  text-transform: uppercase; color: var(--cl-muted);
}
.cl-metric-value {
  font-size: 2rem; font-weight: 700; letter-spacing: -0.02em;
  color: var(--cl-ink); line-height: 1.12; margin-top: 10px;
}
.cl-metric-sub { font-size: 0.78rem; color: var(--cl-muted); margin-top: 7px; line-height: 1.5; }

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
  background: linear-gradient(145deg, #FFFFFF 0%, #F7F3EE 100%);
}
.cl-section {
  display: flex; align-items: baseline; justify-content: space-between;
  gap: 16px; margin: 2.4rem 0 1.1rem 0;
  padding-top: 1rem; border-top: 1px solid var(--cl-border);
}
.cl-section h3 { margin: 0; font-size: 1rem; font-weight: 700; }
.cl-section > span {
  color: var(--cl-faint); font-size: 10px; letter-spacing: 0.1em;
  text-transform: uppercase; text-align: right;
}

.cl-badge {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 2px 8px; border: 1px solid #D8CFBE; border-radius: 4px;
  background: transparent; font-size: 10px; font-weight: 700;
  letter-spacing: 0.08em; text-transform: uppercase; color: #6B6259;
  transition: all 140ms ease;
}
.cl-badge:hover { border-color: var(--cl-accent); color: var(--cl-accent); background: #FDF7F0; }
.cl-badge.positive { border-color: var(--cl-positive); color: var(--cl-positive); background: #F0F6F3; }
.cl-badge.neutral { border-color: #D8CFBE; color: #8C8278; }
.cl-badge.negative { border-color: var(--cl-negative); color: var(--cl-negative); background: #FBF1EF; }
.cl-badge.info { border-color: var(--cl-ink); color: var(--cl-ink); }
.cl-badge.warn { border-color: #8A6A4F; color: #8A6A4F; }
.cl-badge.ok { border-color: var(--cl-positive); color: var(--cl-positive); }

.cl-note {
  border: 0; border-left: 3px solid var(--cl-ink);
  border-radius: 0; padding: 14px 18px;
  background: var(--cl-soft); color: #5A544E;
  font-size: 0.88rem; line-height: 1.7;
}
.cl-note.warn { border-left-color: #8A6A4F; background: #FBF4EF; }
.cl-note.ok { border-left-color: var(--cl-positive); background: #F0F6F3; }
.cl-note.danger { border-left-color: var(--cl-negative); background: #FBF1EF; }
.cl-note strong { color: var(--cl-ink); }

.cl-comment {
  background: transparent; border: 0; border-left: 1px solid #D8CFBE;
  border-radius: 0; padding: 4px 0 4px 18px; margin-bottom: 18px;
  font-size: 0.9rem; line-height: 1.75; color: #4A4440;
}
.cl-comment .cl-comment-meta {
  display: flex; flex-wrap: wrap; gap: 8px;
  font-size: 10px; letter-spacing: 0.04em; color: var(--cl-faint); margin-top: 5px;
}
.cl-empty {
  text-align: left; padding: 44px 0;
  background: transparent; border: 0;
  border-top: 2px solid var(--cl-ink); border-bottom: 1px solid var(--cl-border);
}
.cl-empty .cl-empty-icon { display: none; }
.cl-empty h3 { margin: 0 0 10px 0; font-size: 1.25rem; font-weight: 600; }
.cl-empty p { color: var(--cl-muted); max-width: 620px; margin: 0 0 22px 0; line-height: 1.75; }

/* Home: numbered index lists */
.cl-index { display: grid; grid-template-columns: 1fr 1fr; column-gap: 48px; }
.cl-index-item {
  display: grid; grid-template-columns: 34px 1fr; gap: 12px;
  border-top: 1px solid var(--cl-border); padding: 18px 0 22px 0;
  transition: background 140ms ease;
}
.cl-index-item:hover { background: var(--cl-soft); }
.cl-index-num { font-size: 11px; font-weight: 800; letter-spacing: 0.06em; color: var(--cl-accent); padding-top: 3px; }
.cl-index-title { font-size: 0.98rem; font-weight: 600; letter-spacing: -0.01em; color: var(--cl-ink); }
.cl-index-text { color: var(--cl-muted); font-size: 0.84rem; line-height: 1.65; margin: 5px 0 0 0; }
.cl-steps { border-top: 2px solid var(--cl-ink); }
.cl-step {
  display: grid; grid-template-columns: 34px 1fr; gap: 12px;
  padding: 14px 0; border-bottom: 1px solid var(--cl-border);
}
.cl-step-num { font-size: 11px; font-weight: 800; letter-spacing: 0.06em; color: var(--cl-faint); padding-top: 3px; }
.cl-step-title { font-size: 0.92rem; font-weight: 600; color: var(--cl-ink); }
.cl-step-text { color: var(--cl-muted); font-size: 0.82rem; line-height: 1.6; margin-top: 3px; }

/* ---------------------------------------------------------------- controls */
.stTabs [data-baseweb="tab-list"] {
  gap: 30px; background: transparent; padding: 0;
  border: 0; border-bottom: 2px solid var(--cl-border); border-radius: 0;
}
.stTabs [data-baseweb="tab"] {
  border-radius: 0; padding: 10px 0; background: transparent;
  font-weight: 600; font-size: 0.88rem; color: var(--cl-muted);
  transition: color 140ms ease;
}
.stTabs [data-baseweb="tab"]:hover { color: var(--cl-ink); }
.stTabs [aria-selected="true"] { background: transparent !important; color: var(--cl-accent) !important; }
.stTabs [data-baseweb="tab-highlight"] { background: var(--cl-accent); height: 3px; border-radius: 2px; }
.stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 1.4rem; }

div[data-testid="stMetric"] {
  background: transparent; border: 0; border-top: 1px solid var(--cl-border);
  border-radius: 0; padding: 10px 0 0 0;
}
div[data-testid="stMetricLabel"] p {
  color: var(--cl-muted); text-transform: uppercase;
  letter-spacing: 0.14em; font-size: 10px; font-weight: 700;
}
div[data-testid="stMetricValue"] { font-weight: 700; letter-spacing: -0.015em; }

div[data-testid="stDataFrame"] {
  border-radius: 8px; overflow: hidden; border: 1px solid var(--cl-border);
}
[data-testid="stExpander"] {
  background: var(--cl-surface); border: 1px solid var(--cl-border); border-radius: 8px;
}
[data-testid="stExpander"] summary { font-weight: 600; font-size: 0.88rem; padding: 3px 0; }
div[data-testid="stForm"] {
  border: 1px solid var(--cl-border); border-radius: 8px; padding: 1.6rem 1.6rem 1rem 1.6rem;
  background: var(--cl-surface);
}
[data-testid="stTabs"] [data-baseweb="tab-panel"] { padding-top: 1.4rem; }

.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius: 6px; border: 1px solid var(--cl-ink);
  background: var(--cl-surface); color: var(--cl-ink);
  font-weight: 600; font-size: 0.85rem; letter-spacing: 0.01em;
  padding: 0.46rem 1.15rem; min-height: 2.35rem; box-shadow: 0 1px 2px rgba(0,0,0,0.04);
  transition: all 150ms ease;
}
.stButton > button p, .stDownloadButton > button p, .stFormSubmitButton > button p,
.stButton > button span, .stDownloadButton > button span, .stFormSubmitButton > button span {
  color: inherit; margin: 0;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
  background: #1C1917; color: #FFFFFF; border-color: #1C1917;
}
.stButton > button:focus:not(:active), .stDownloadButton > button:focus:not(:active),
.stFormSubmitButton > button:focus:not(:active) {
  border-color: var(--cl-accent); box-shadow: 0 0 0 1px var(--cl-accent); color: var(--cl-ink);
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
  background: var(--cl-accent); color: #FFFFFF; border-color: var(--cl-accent);
  box-shadow: 0 2px 6px rgba(196,106,42,0.3);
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
.stFormSubmitButton > button:disabled { opacity: 0.45; background: #F7F3EE; color: #A8A097; }

/* React Aria widgets (current Streamlit) plus legacy BaseWeb selectors. */
[data-testid="stTextInputRootElement"],
[data-testid="stNumberInputContainer"],
[data-testid="stTextAreaRootElement"],
[data-testid="stDateInput"] [role="group"],
[data-testid="stSelectbox"] [role="group"],
[data-testid="stMultiSelect"] [role="group"],
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
  border-radius: 6px !important; background: #FFFFFF !important;
  border: 1px solid #D8CFBE !important; box-shadow: none !important;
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
[data-testid="stNumberInputContainer"] button { border-radius: 6px !important; background: transparent !important; }
[data-testid="stMultiSelect"] [data-tag] {
  border-radius: 4px !important; background: #F7F3EE !important;
  border: 1px solid #D8CFBE !important; color: var(--cl-ink) !important;
}
[data-testid="stMultiSelect"] [data-tag] span,
[data-testid="stMultiSelect"] [data-tag] button { color: var(--cl-ink) !important; }
[data-testid="stMultiSelect"] [data-tag] button:hover { color: var(--cl-accent) !important; }
[data-testid="stCheckbox"] label > div:first-of-type { border-radius: 5px !important; }
button[data-testid^="stBaseButton"] { border-radius: 6px; }
input, textarea { font-size: 0.91rem !important; color: var(--cl-ink) !important; }
[data-testid="stVerticalBlock"] { gap: 1rem; }
[data-testid="stHorizontalBlock"] { gap: 1.2rem; }
[role="listbox"], [data-baseweb="popover"] > div { border-radius: 8px !important; background: #FFFFFF !important; border: 1px solid var(--cl-border) !important; box-shadow: 0 8px 24px rgba(0,0,0,0.08); }
[data-testid="stFileUploaderDropzone"] {
  background: #FAF8F5; border: 2px dashed #D8CFBE; border-radius: 8px;
  transition: all 150ms ease;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--cl-accent); background: #FDF7F0; }

[data-testid="stProgress"] [role="progressbar"] { background: #E7DFD8 !important; border-radius: 4px !important; }
[data-testid="stProgress"] [role="progressbar"] > div { background: var(--cl-accent) !important; border-radius: 4px !important; }
[data-testid="stAlert"] {
  border-radius: 8px; background: var(--cl-soft);
  border: 1px solid var(--cl-border); border-left: 3px solid var(--cl-ink);
  color: #4A4440;
}
[data-testid="stAlertContainer"] {
  background: transparent !important; border-radius: 8px !important;
  padding: 14px 18px !important; color: #4A4440 !important;
}
[data-testid="stAlert"] p,
[data-testid="stAlertContentError"],
[data-testid="stAlertContentWarning"],
[data-testid="stAlertContentSuccess"],
[data-testid="stAlertContentInfo"] { color: #4A4440 !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) { border-left-color: var(--cl-negative); }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) { border-left-color: #8A6A4F; }
[data-testid="stToast"], .stToast {
  border-radius: 8px; background: #FFFFFF;
  border: 1px solid var(--cl-ink); box-shadow: 0 8px 24px rgba(0,0,0,0.12);
}
[data-testid="stFileUploaderDropzone"] button {
  border-radius: 6px; border: 1px solid var(--cl-ink);
  background: #FFFFFF; color: var(--cl-ink);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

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
        font=dict(family='"Inter", "Segoe UI", "Helvetica Neue", Helvetica, Arial, sans-serif', color=INK, size=11),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=6, r=6, t=34, b=6),
        colorway=CATEGORICAL,
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=BORDER, font=dict(color=INK, size=11)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10, color=MUTED),
            bgcolor="rgba(255,255,255,0.8)",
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
        showgrid=True, gridcolor="#F2EDE6", zeroline=False, linecolor=BORDER,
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
