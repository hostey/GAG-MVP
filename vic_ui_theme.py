"""Shared GAGS-VIC design system: presentation only; no business logic."""
import html
import streamlit as st

_CSS = """
<style>
:root {--vic-navy:#163452;--vic-blue:#245caa;--vic-ink:#172a42;--vic-muted:#62748a;--vic-line:#e1e8f1;--vic-bg:#ffffff}
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stHeader"],.main {background:#ffffff !important;color:#172a42}
.block-container {max-width:1390px;padding-top:1.8rem;padding-bottom:4rem}
[data-testid="stSidebar"],[data-testid="stSidebarContent"] {background:#ffffff !important;border-right:1px solid #e3e9f2}
[data-testid="stSidebar"] * {color:#243952 !important}
[data-testid="stSidebar"] a[aria-current="page"], [data-testid="stSidebar"] [aria-selected="true"] {background:#edf4ff !important;color:#174c96 !important;border-radius:9px}
.vic-hero {padding:31px 34px 27px;border-radius:18px;background:#ffffff;color:#172a42;margin-bottom:19px;border:1px solid #dfe8f3;border-left:5px solid #245caa;box-shadow:0 6px 22px rgba(28,57,92,.045)}
.vic-kicker {font-size:.75rem;font-weight:800;letter-spacing:.15em;color:#245caa;text-transform:uppercase;margin-bottom:12px}
.vic-hero h1 {font-size:clamp(1.7rem,3vw,2.65rem);font-weight:780;line-height:1.14;margin:0 0 10px;color:#172a42}
.vic-hero p {font-size:.96rem;color:#526781;max-width:820px;line-height:1.65;margin:0}
.vic-pill {display:inline-block;border:1px solid #c9dcf5;border-radius:30px;padding:5px 11px;font-size:.75rem;margin-top:16px;color:#23579c;background:#f5f9ff}
.vic-section {display:flex;align-items:center;gap:12px;margin:28px 0 12px}
.vic-section .vic-number {display:grid;place-items:center;width:31px;height:31px;border-radius:10px;background:#eaf2ff;color:#2456a0;font-size:.8rem;font-weight:800}
.vic-section h3 {margin:0;font-size:1.1rem;font-weight:760;color:#18314f}
.vic-section p {margin:3px 0 0;color:#6d7e93;font-size:.83rem}
[data-testid="stVerticalBlockBorderWrapper"] {background:#fff;border:1px solid #e2e9f3 !important;border-radius:15px !important;box-shadow:0 4px 18px rgba(35,62,100,.035)}
[data-testid="stMetric"] {background:#fff;border:1px solid #dfe7f1;border-radius:13px;padding:17px 18px}
[data-testid="stMetricLabel"] {color:#66768c}
[data-testid="stMetricValue"] {color:#163b70;font-weight:750}
.stButton button[kind="primary"],.stFormSubmitButton button[kind="primary"] {background:#2358a6;color:#fff;border-radius:10px;border:none;padding:.6rem 1.2rem;font-weight:700}
.stButton button[kind="primary"]:hover,.stFormSubmitButton button[kind="primary"]:hover {background:#174781;color:#fff}
[data-testid="stFileUploader"] {border-radius:12px}
[data-testid="stDataFrame"] {border:1px solid #e2e9f3;border-radius:11px;overflow:hidden}
.vic-footnote {font-size:.8rem;color:#63768e;border-left:3px solid #9ab8e2;padding:8px 12px;background:#f5f9ff;border-radius:4px;margin:10px 0 17px}
@media(max-width:700px){.vic-hero{padding:22px 19px}.block-container{padding-left:1rem;padding-right:1rem}}
</style>
"""

def setup():
    st.markdown(_CSS,unsafe_allow_html=True)

def hero(phase,title,description,pill='Evidence-led analysis · Human-reviewed decisions'):
    st.markdown(f'<div class="vic-hero"><div class="vic-kicker">GAGS / VENTURE INTELLIGENCE / PHASE {html.escape(str(phase))}</div><h1>{html.escape(title)}</h1><p>{html.escape(description)}</p><span class="vic-pill">{html.escape(pill)}</span></div>',unsafe_allow_html=True)

def section(number,title,description=''):
    st.markdown(f'<div class="vic-section"><span class="vic-number">{html.escape(str(number))}</span><div><h3>{html.escape(title)}</h3><p>{html.escape(description)}</p></div></div>',unsafe_allow_html=True)

def note(message):
    st.markdown(f'<div class="vic-footnote">{html.escape(message)}</div>',unsafe_allow_html=True)
