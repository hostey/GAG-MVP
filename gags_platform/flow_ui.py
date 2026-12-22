"""Shared visual language for the GAGS submission and assurance pathway."""
from __future__ import annotations

import html

import streamlit as st


STEPS = (
    ("01", "Submit & register"),
    ("02", "Scope & version"),
    ("03", "Scientific & AI assurance"),
    ("04", "Independent review & reports"),
)

_WORKFLOW_CSS = """
<style>
:root {
  --gags-ink:#14283f; --gags-muted:#526579; --gags-teal:#087e75;
  --gags-teal-deep:#075f59; --gags-gold:#b78735; --gags-line:#dbe4e9;
  --gags-canvas:#f6f9fa; --gags-white:#fff;
}
.stApp { background:var(--gags-canvas); color:var(--gags-ink); }
.block-container { max-width:1420px; padding-top:1.7rem; padding-bottom:3.4rem; }
h1,h2,h3 { color:var(--gags-ink); letter-spacing:-.025em; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#f4f8f8 0%,#f5f7fa 100%); border-right:1px solid var(--gags-line); }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#42576b; }
[data-testid="stSidebarNav"] { padding-top:.35rem; }
[data-testid="stSidebarNav"] a { border-radius:9px; margin:2px 5px; transition:background .15s ease,color .15s ease; }
[data-testid="stSidebarNav"] a:hover { background:#e5f1ef; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background:#dcefeb; color:#075f59; font-weight:700; }
[data-testid="stSidebarNav"] [data-testid="stSidebarNavSeparator"] { color:#526579; font-weight:700; }
[data-testid="stMetric"] { background:white; border:1px solid var(--gags-line); border-radius:14px; padding:14px 16px; box-shadow:0 4px 18px rgba(20,40,63,.04); }
[data-testid="stAlert"] { border-radius:12px; }
[data-testid="stExpander"] { border:1px solid var(--gags-line); border-radius:14px; background:#fff; }
div[data-testid="stForm"] { border:1px solid var(--gags-line); border-radius:16px; padding:1.1rem 1.1rem .55rem; background:#fff; }
div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div, div[data-baseweb="select"] > div { border-radius:10px !important; }
div[data-baseweb="input"]:focus-within > div, div[data-baseweb="textarea"]:focus-within > div, div[data-baseweb="select"]:focus-within > div { border-color:var(--gags-teal) !important; box-shadow:0 0 0 3px rgba(8,126,117,.15) !important; }
.gags-brand { display:flex; align-items:center; gap:11px; padding:7px 3px 15px; margin-bottom:12px; border-bottom:1px solid #dbe4e9; }
.gags-brand-mark { width:38px; height:38px; border-radius:12px; display:flex; align-items:center; justify-content:center; background:linear-gradient(145deg,#087e75,#17466a); color:#fff; font-weight:800; font-size:17px; box-shadow:0 7px 15px rgba(8,126,117,.18); }
.gags-brand-name { color:#14283f; font-weight:800; letter-spacing:.04em; font-size:.95rem; }
.gags-brand-sub { color:#63778b; font-size:.65rem; letter-spacing:.1em; text-transform:uppercase; margin-top:2px; }
.gags-hero { position:relative; overflow:hidden; border:1px solid #d5e3e2; border-radius:22px; padding:30px 34px; margin:4px 0 20px; background:radial-gradient(circle at 91% 4%,rgba(183,135,53,.12),transparent 28%),linear-gradient(118deg,#fff 4%,#f0f7f6 100%); box-shadow:0 14px 40px rgba(20,40,63,.06); }
.gags-kicker { color:#087e75; text-transform:uppercase; letter-spacing:.14em; font-size:.7rem; font-weight:800; margin-bottom:10px; }
.gags-hero h1 { margin:0 0 9px; font-size:clamp(1.8rem,3vw,2.65rem); line-height:1.12; font-weight:800; }
.gags-hero p { color:#526579; max-width:850px; line-height:1.65; margin:0; font-size:.98rem; }
.gags-flow { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; margin:12px 0 24px; }
.gags-flow-step { position:relative; min-height:94px; border:1px solid #dbe4e9; border-radius:14px; padding:13px 14px 12px; background:rgba(255,255,255,.9); }
.gags-flow-step.active { border-color:#087e75; background:linear-gradient(145deg,#e9f5f2,#fff); box-shadow:0 8px 22px rgba(8,126,117,.09); }
.gags-flow-num { display:block; color:#087e75; font-size:.68rem; font-weight:800; letter-spacing:.1em; margin-bottom:8px; }
.gags-flow-title { color:#14283f; font-weight:700; font-size:.82rem; line-height:1.35; }
.gags-panel { height:100%; border:1px solid #dbe4e9; background:#fff; border-radius:16px; padding:19px; box-shadow:0 8px 24px rgba(20,40,63,.045); }
.gags-panel-label { color:#087e75; font-size:.67rem; text-transform:uppercase; font-weight:800; letter-spacing:.12em; margin:0 0 8px; }
.gags-panel-title { color:#14283f; font-weight:800; font-size:1rem; margin:0 0 7px; }
.gags-panel-text { color:#526579; font-size:.87rem; line-height:1.55; margin:0; }
.gags-note { border-left:3px solid #b78735; border-radius:0 10px 10px 0; padding:12px 15px; background:#fbf7ef; color:#584b35; font-size:.87rem; line-height:1.5; margin:12px 0 18px; }
.gags-section-title { margin:1.3rem 0 .45rem; color:#14283f; font-size:1.18rem; font-weight:800; }
.gags-muted { color:#526579; }
@media (max-width:850px) { .gags-flow { grid-template-columns:repeat(2,minmax(0,1fr)); } .gags-hero { padding:24px 22px; } }
@media (max-width:520px) { .gags-flow { grid-template-columns:1fr; } .gags-flow-step { min-height:0; } .block-container { padding-top:1.2rem; } }
@media (prefers-reduced-motion:reduce) { *,*::before,*::after { scroll-behavior:auto !important; transition:none !important; } }
</style>
"""

_SIDEBAR_CSS = """
<style>
[data-testid="stSidebar"] { background:linear-gradient(180deg,#f4f8f8 0%,#f5f7fa 100%); border-right:1px solid #dbe4e9; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#42576b; }
[data-testid="stSidebarNav"] { padding-top:.35rem; }
[data-testid="stSidebarNav"] a { border-radius:9px; margin:2px 5px; transition:background .15s ease,color .15s ease; }
[data-testid="stSidebarNav"] a:hover { background:#e5f1ef; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background:#dcefeb; color:#075f59; font-weight:700; }
[data-testid="stSidebarNav"] [data-testid="stSidebarNavSeparator"] { color:#526579; font-weight:700; }
.gags-brand { display:flex; align-items:center; gap:11px; padding:7px 3px 15px; margin-bottom:12px; border-bottom:1px solid #dbe4e9; }
.gags-brand-mark { width:38px; height:38px; border-radius:12px; display:flex; align-items:center; justify-content:center; background:linear-gradient(145deg,#087e75,#17466a); color:#fff; font-weight:800; font-size:17px; box-shadow:0 7px 15px rgba(8,126,117,.18); }
.gags-brand-name { color:#14283f; font-weight:800; letter-spacing:.04em; font-size:.95rem; }
.gags-brand-sub { color:#63778b; font-size:.65rem; letter-spacing:.1em; text-transform:uppercase; margin-top:2px; }
</style>
"""

_GAGS_WHITE_CSS = """
<style>
:root { --gags-canvas:#ffffff; --gags-white:#ffffff; }
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stMainBlockContainer"], section.main { background:#ffffff !important; }
[data-testid="stHeader"] { background:rgba(255,255,255,.98) !important; }
[data-testid="stSidebar"] { background:#ffffff !important; border-right:1px solid #e1e6eb !important; }
[data-testid="stSidebarNav"] a:hover { background:#f3f6f8 !important; }
[data-testid="stSidebarNav"] a[aria-current="page"] { background:#eef4f3 !important; color:#075f59 !important; }
.gags-hero { background:#ffffff !important; border-color:#e1e6eb !important; box-shadow:0 8px 28px rgba(20,40,63,.045) !important; }
.gags-flow-step, .gags-flow-step.active, .gags-panel, .gags-note,
[data-testid="stMetric"], [data-testid="stExpander"], div[data-testid="stForm"] {
  background:#ffffff !important;
}
.gags-flow-step.active { border-color:#087e75 !important; box-shadow:0 4px 16px rgba(8,126,117,.07) !important; }
[data-baseweb="tab-list"] { background:#ffffff !important; border-bottom:1px solid #e1e6eb !important; }
[data-baseweb="tab"] { background:#ffffff !important; color:#41566c !important; }
[data-baseweb="tab"][aria-selected="true"] { color:#075f59 !important; }
div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div { background:#ffffff !important; }
div[data-testid="stDataFrame"], [data-testid="stTable"] { background:#ffffff !important; }
</style>
"""


def inject_workflow_style(*, sidebar_brand: bool = False) -> None:
    st.markdown(_SIDEBAR_CSS if sidebar_brand else _WORKFLOW_CSS, unsafe_allow_html=True)
    if sidebar_brand:
        st.sidebar.markdown(
            '<div class="gags-brand"><div class="gags-brand-mark">G</div>'
            '<div><div class="gags-brand-name">GAGS</div>'
            '<div class="gags-brand-sub">Global AI Governance Framework</div></div></div>',
            unsafe_allow_html=True,
        )


def inject_gags_white_style() -> None:
    """Apply the white institutional palette only on GAGS-owned screens."""
    st.markdown(_GAGS_WHITE_CSS, unsafe_allow_html=True)


def render_hero(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(
        '<section class="gags-hero"><div class="gags-kicker">'
        + html.escape(kicker)
        + '</div><h1>' + html.escape(title) + '</h1><p>'
        + html.escape(subtitle) + '</p></section>',
        unsafe_allow_html=True,
    )


def render_flow(active_step: int) -> None:
    cards = []
    for index, (number, title) in enumerate(STEPS, start=1):
        active = " active" if index == active_step else ""
        cards.append(
            f'<div class="gags-flow-step{active}" aria-current="{"step" if index == active_step else "false"}">'
            f'<span class="gags-flow-num">STEP {number}</span>'
            f'<div class="gags-flow-title">{html.escape(title)}</div></div>'
        )
    st.markdown('<div class="gags-flow" aria-label="GAGS assurance pathway">' + "".join(cards) + '</div>', unsafe_allow_html=True)
