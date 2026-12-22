"""GAGS shared design system — single source of truth for CSS and HTML helpers.

Usage:
    from gags_ui_styles import inject, hero, chip_row, group, rule, \
                              kpi_card, status_pill, error_card, empty_state, \
                              project_header

    inject()                                     # once, after set_page_config
    hero("GAGS 3.0 · Venture intelligence", "Title", "Subtitle")
    chip_row("Versioned", "Self-declared", "WCAG 2.2 AA")
    group("Section label")

Design contract:
    • This module owns all tokens (colour, spacing, radii), all generic
      components, and all Streamlit widget overrides.
    • Page files own ONLY page-specific components (hub bar, profile
      context card, archive card, etc.).
    • Every helper escapes user content unless its docstring says otherwise.
"""
from __future__ import annotations

import html
from typing import Literal

import streamlit as st


# ══════════════════════════════════════════════════════════════════════════════
# CSS — organized into numbered sections. Read the section headers to navigate.
# ══════════════════════════════════════════════════════════════════════════════

_CSS = """
<style>
/* ═══════════════════════════════════════════════════════════════════════════
   01 · DESIGN TOKENS
   ═══════════════════════════════════════════════════════════════════════════ */
:root {
  --vic-teal:   #14b8a6;
  --vic-indigo: #6366f1;
  --vic-ink:    #0f172a;
  --vic-line:   rgba(148, 163, 184, .26);
  --vic-soft:   rgba(148, 163, 184, .08);
  --vic-good:   #059669;
  --vic-warn:   #d97706;
  --vic-bad:    #dc2626;
}

/* ═══════════════════════════════════════════════════════════════════════════
   02 · GLOBAL RESET & CANVAS
   Padding-top set to 2rem so the first card never sits under Streamlit's
   floating header toolbar.
   ═══════════════════════════════════════════════════════════════════════════ */
.block-container {
  padding-top: 2rem;
  padding-bottom: 4rem;
  max-width: 1320px;
}

/* ═══════════════════════════════════════════════════════════════════════════
   03 · LAYOUT PRIMITIVES
   ═══════════════════════════════════════════════════════════════════════════ */
.vic-rule {
  height: 1px;
  background: var(--vic-line);
  margin: 1.5rem 0 1rem;
}

/* ═══════════════════════════════════════════════════════════════════════════
   04 · COMPONENTS
   ═══════════════════════════════════════════════════════════════════════════ */

/* ── 4.1 · Hero ─────────────────────────────────────────────────────────── */
.vic-hero {
  padding: 26px 26px 22px;
  border: 1px solid var(--vic-line);
  background: linear-gradient(120deg, rgba(20,184,166,.10), rgba(99,102,241,.06));
  border-radius: 18px;
  margin-bottom: 18px;
  text-align: center;
}
.vic-hero .kicker {
  color: var(--vic-teal);
  font-size: .74rem;
  font-weight: 700;
  letter-spacing: .12em;
  text-transform: uppercase;
}
.vic-hero h1 {
  margin: 8px 0 6px;
  font-size: 2rem;
  font-weight: 800;
  letter-spacing: -.01em;
  line-height: 1.2;
}
.vic-hero p {
  margin: 0 auto;
  opacity: .82;
  font-size: .95rem;
  max-width: 640px;
  line-height: 1.55;
}

/* ── 4.2 · Section group labels ─────────────────────────────────────────── */
.vic-group {
  position: relative;
  margin: 1.3rem 0 .55rem;
  padding-left: 12px;
  font-weight: 700;
  font-size: .76rem;
  letter-spacing: .1em;
  text-transform: uppercase;
  opacity: .85;
}
.vic-group:first-of-type { margin-top: .2rem; }
.vic-group::before {
  content: "";
  position: absolute;
  left: 0;
  top: 2px;
  bottom: 2px;
  width: 3px;
  border-radius: 3px;
  background: linear-gradient(180deg, var(--vic-teal), var(--vic-indigo));
}

/* ── 4.3 · Chips ────────────────────────────────────────────────────────── */
.vic-strip {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: .2rem 0 1.5rem;
  justify-content: center;
}
.vic-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 5px 12px;
  border-radius: 999px;
  font-size: .74rem;
  font-weight: 600;
  letter-spacing: .03em;
  border: 1px solid var(--vic-line);
  background: var(--vic-soft);
}
.vic-chip.accent {
  border-color: rgba(20,184,166,.48);
  background: linear-gradient(135deg, rgba(20,184,166,.16), rgba(99,102,241,.14));
}

/* ── 4.4 · KPI cards ────────────────────────────────────────────────────── */
.vic-kpi {
  position: relative;
  height: 100%;
  padding: 15px 17px;
  border-radius: 14px;
  border: 1px solid var(--vic-line);
  background: linear-gradient(180deg, rgba(20,184,166,.09), rgba(99,102,241,.045));
  box-shadow: 0 10px 26px -20px rgba(15,23,42,.9);
  overflow: hidden;
  margin-bottom: 10px;
}
.vic-kpi::after {
  content: "";
  position: absolute;
  left: 0;
  top: 0;
  width: 100%;
  height: 3px;
  background: linear-gradient(90deg, var(--vic-teal), var(--vic-indigo));
}
.vic-kpi .lbl {
  font-size: .68rem;
  letter-spacing: .1em;
  text-transform: uppercase;
  font-weight: 700;
  opacity: .72;
}
.vic-kpi .val {
  font-size: 1.42rem;
  font-weight: 800;
  line-height: 1.2;
  margin-top: 5px;
  letter-spacing: -.01em;
  font-variant-numeric: tabular-nums;
}
.vic-kpi .sub {
  font-size: .72rem;
  opacity: .66;
  margin-top: 5px;
  line-height: 1.35;
}
.vic-kpi.good .val { color: var(--vic-good); }
.vic-kpi.warn .val { color: var(--vic-warn); }
.vic-kpi.bad  .val { color: var(--vic-bad); }

/* ── 4.5 · Status pills ─────────────────────────────────────────────────── */
.vic-status {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 10px 12px;
  border-radius: 12px;
  border: 1px solid var(--vic-line);
  background: var(--vic-soft);
  font-size: .82rem;
  font-weight: 600;
}
.vic-status .sym {
  width: 20px;
  height: 20px;
  border-radius: 50%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: .78rem;
  font-weight: 800;
  flex-shrink: 0;
}
.vic-status.good {
  border-color: rgba(5,150,105,.42);
  background: rgba(5,150,105,.10);
}
.vic-status.good .sym { background: rgba(5,150,105,.22); color: var(--vic-good); }
.vic-status.pending {
  border-color: rgba(217,119,6,.42);
  background: rgba(217,119,6,.10);
}
.vic-status.pending .sym { background: rgba(217,119,6,.22); color: var(--vic-warn); }
.vic-status .label { flex: 1; }
.vic-status .cap { font-weight: 500; font-size: .72rem; opacity: .72; }

/* ── 4.6 · Project header ───────────────────────────────────────────────── */
.vic-project-head {
  padding: 16px 20px;
  border: 1px solid var(--vic-line);
  border-radius: 14px;
  background: linear-gradient(120deg, rgba(20,184,166,.08), rgba(99,102,241,.04));
  margin: 6px 0 14px;
}
.vic-project-head h3 {
  margin: 0 0 8px;
  font-weight: 800;
  font-size: 1.22rem;
}
.vic-project-head .meta {
  font-size: .8rem;
  opacity: .72;
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
}
.vic-project-head .meta .sep { opacity: .35; }
.vic-project-head .desc {
  margin: 10px 0 0;
  font-size: .9rem;
  opacity: .84;
  line-height: 1.5;
  white-space: pre-wrap;
}

/* ── 4.7 · Error card ───────────────────────────────────────────────────── */
.vic-error-card {
  border: 1px solid rgba(220,38,38,.42);
  background: rgba(220,38,38,.06);
  border-radius: 14px;
  padding: 18px 20px;
  margin-bottom: 12px;
}
.vic-error-card h4 {
  margin: 0 0 6px;
  font-weight: 700;
  color: var(--vic-bad);
  font-size: 1rem;
}
.vic-error-card p {
  margin: 0;
  opacity: .85;
  font-size: .88rem;
  line-height: 1.55;
}
.vic-error-card code {
  background: rgba(15,23,42,.08);
  padding: 1px 6px;
  border-radius: 5px;
  font-size: .84em;
}

/* ── 4.8 · Empty state ──────────────────────────────────────────────────── */
.vic-empty {
  border: 1px dashed var(--vic-line);
  border-radius: 16px;
  padding: 34px 22px;
  text-align: center;
  background: var(--vic-soft);
}
.vic-empty h4 { margin: 0 0 8px; font-weight: 700; }
.vic-empty p { margin: 0; opacity: .72; font-size: .88rem; }

/* ═══════════════════════════════════════════════════════════════════════════
   05 · STREAMLIT WIDGET OVERRIDES
   ═══════════════════════════════════════════════════════════════════════════ */

/* ── 5.1 · Form containers ──────────────────────────────────────────────── */
div[data-testid="stForm"] {
  border: 1px solid var(--vic-line);
  border-radius: 16px;
  padding: 1.1rem 1.1rem .5rem;
  background: linear-gradient(180deg, rgba(148,163,184,.05), rgba(148,163,184,.01));
}

/* ── 5.2 · Inputs, selects, textareas ───────────────────────────────────── */
label[data-testid="stWidgetLabel"] p {
  font-weight: 600;
  font-size: .82rem;
  opacity: .9;
}
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"] > div { border-radius: 10px !important; }
div[data-baseweb="input"]:focus-within > div,
div[data-baseweb="select"]:focus-within > div,
div[data-baseweb="textarea"]:focus-within > div {
  border-color: var(--vic-teal) !important;
  box-shadow: 0 0 0 3px rgba(20,184,166,.2) !important;
}

/* ── 5.3 · Buttons ──────────────────────────────────────────────────────── */
.stFormSubmitButton > button,
.stDownloadButton > button,
.stButton > button {
  border-radius: 11px;
  font-weight: 600;
}
.stFormSubmitButton > button[kind="primary"],
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, var(--vic-teal), var(--vic-indigo));
  border: 0;
  color: #fff;
  box-shadow: 0 12px 28px -18px rgba(20,184,166,.95);
  transition: transform .12s ease, filter .12s ease;
}
.stFormSubmitButton > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:hover {
  transform: translateY(-1px);
  filter: brightness(1.06);
}
.stDownloadButton > button { border: 1px solid var(--vic-line); }

/* ── 5.4 · Tabs ─────────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
  gap: 6px;
  border-bottom: 1px solid var(--vic-line);
}
.stTabs [data-baseweb="tab"] {
  height: auto;
  padding: 9px 15px;
  border-radius: 11px 11px 0 0;
  font-weight: 600;
}
.stTabs [data-baseweb="tab-highlight"] {
  background: linear-gradient(90deg, var(--vic-teal), var(--vic-indigo));
  height: 3px;
  border-radius: 3px;
}

/* ── 5.5 · Expanders, dataframes, alerts ────────────────────────────────── */
[data-testid="stExpander"] {
  border: 1px solid var(--vic-line);
  border-radius: 12px;
  overflow: hidden;
}
[data-testid="stDataFrame"] {
  border: 1px solid var(--vic-line);
  border-radius: 12px;
  overflow: hidden;
}
[data-testid="stAlert"] { border-radius: 12px; }

/* ═══════════════════════════════════════════════════════════════════════════
   06 · RESPONSIVE
   ═══════════════════════════════════════════════════════════════════════════ */
@media (max-width: 640px) {
  .block-container { padding-top: 1.4rem; }
  .vic-hero { padding: 20px 16px 16px; }
  .vic-hero h1 { font-size: 1.6rem; }
  .vic-project-head .meta { font-size: .74rem; }
}
</style>
"""


# ══════════════════════════════════════════════════════════════════════════════
# INJECTION
# ══════════════════════════════════════════════════════════════════════════════

def inject() -> None:
    """Inject the full GAGS design system. Call once per page, after st.set_page_config()."""
    st.markdown(_CSS, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# HTML ESCAPING
# ══════════════════════════════════════════════════════════════════════════════

def escape(text) -> str:
    """Escape any value for safe HTML interpolation."""
    return html.escape(str(text))


# ══════════════════════════════════════════════════════════════════════════════
# COMPONENT HELPERS — all escape user content unless documented otherwise
# ══════════════════════════════════════════════════════════════════════════════

def hero(kicker: str, title: str, subtitle: str = "") -> None:
    """Render the centered page hero. All arguments are escaped."""
    sub = f'<p>{escape(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="vic-hero">'
        f'<div class="kicker">{escape(kicker)}</div>'
        f'<h1>{escape(title)}</h1>'
        f'{sub}'
        f'</div>',
        unsafe_allow_html=True,
    )


def chip_row(*chips: str, accent_first: bool = True) -> None:
    """Render a centered row of chips. All arguments are escaped."""
    rendered = "".join(
        f'<span class="vic-chip{" accent" if accent_first and i == 0 else ""}">'
        f'{escape(c)}</span>'
        for i, c in enumerate(chips)
    )
    st.markdown(f'<div class="vic-strip">{rendered}</div>', unsafe_allow_html=True)


def group(title: str) -> None:
    """Render a section group label. Argument is escaped."""
    st.markdown(f'<div class="vic-group">{escape(title)}</div>', unsafe_allow_html=True)


def rule() -> None:
    """Render a thin horizontal rule."""
    st.markdown('<div class="vic-rule"></div>', unsafe_allow_html=True)


def kpi_card(
    label: str,
    value: str,
    sub: str = "",
    tone: Literal["neutral", "good", "warn", "bad"] = "neutral",
) -> None:
    """Render a KPI card. All arguments are escaped."""
    st.markdown(
        f'<div class="vic-kpi {tone}">'
        f'<div class="lbl">{escape(label)}</div>'
        f'<div class="val">{escape(value)}</div>'
        f'<div class="sub">{escape(sub)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def status_pill(label: str, state: Literal["good", "pending"]) -> None:
    """Render a WCAG-safe status pill (symbol + label + text)."""
    sym = "✓" if state == "good" else "○"
    cap = "Saved" if state == "good" else "Pending"
    st.markdown(
        f'<div class="vic-status {state}">'
        f'<span class="sym" aria-hidden="true">{sym}</span>'
        f'<span class="label">{escape(label)}</span>'
        f'<span class="cap">{cap}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def error_card(title: str, body_html: str, code: str | None = None) -> None:
    """Render a styled error card.

    Args:
        title: escaped before render.
        body_html: RAW HTML. Caller is responsible for escaping user content
                   with html.escape(...). Enables inline <code> tags.
        code: optional monospace block below the card (escaped by st.code).
    """
    st.markdown(
        f'<div class="vic-error-card">'
        f'<h4>{escape(title)}</h4>'
        f'<p>{body_html}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if code:
        st.code(code)


def empty_state(title: str, body: str) -> None:
    """Render a centered empty-state card. All arguments are escaped."""
    st.markdown(
        f'<div class="vic-empty">'
        f'<h4>{escape(title)}</h4>'
        f'<p>{escape(body)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def project_header(
    name: str,
    meta_bits: list[str],
    description: str | None = None,
) -> None:
    """Render a project context header card. All arguments are escaped."""
    meta_line = '<span class="sep">·</span>'.join(
        f'<span>{escape(b)}</span>' for b in meta_bits
    )
    desc = f'<div class="desc">{escape(description)}</div>' if description else ""
    st.markdown(
        f'<div class="vic-project-head">'
        f'<h3>{escape(name)}</h3>'
        f'<div class="meta">{meta_line}</div>'
        f'{desc}'
        f'</div>',
        unsafe_allow_html=True,
    )