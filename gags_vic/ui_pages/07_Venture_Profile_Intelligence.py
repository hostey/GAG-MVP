"""GAGS venture profile editor — standards-aligned, white-first, project-scoped, persistent.

Aligned to:
  • ICAEW Financial Modelling Code (declared inputs separated from derived outputs)
  • FAST Standard (documented purpose, no hidden logic)
  • WCAG 2.2 AA (contrast, focus states, no colour-only encoding)
  • ISO 8601 timestamps; semantic markup for the profile header

Drop-in replacement for pages/07_Venture_Profile_Intelligence.py.
"""
from __future__ import annotations

import html
import os
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from gags_vic.workflow.venture_sync import database_path, choose_venture, commit_venture_selection
from gags_platform.workspace import list_projects
from gags_platform.venture_profile import (
    BUSINESS_MODELS, PRODUCT_TYPES, STAGES, FIELDS,
    get_venture_profile, save_venture_profile, list_profile_history,
)


# ── Page shell ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GAGS | Venture Profile",
    page_icon="🗂️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Design system ───────────────────────────────────────────────────────────
def inject_css() -> None:
    st.markdown(
        """
<style>
:root {
  --vic-teal: #14b8a6;
  --vic-indigo: #6366f1;
  --vic-line: rgba(148, 163, 184, .26);
  --vic-soft: rgba(148, 163, 184, .08);
}
.block-container { padding-top: 1.2rem; padding-bottom: 4rem; max-width: 1320px; }

/* ---------- Hero (centered) ---------- */
.vic-hero {
  padding: 26px 26px 22px; border: 1px solid var(--vic-line);
  background: linear-gradient(120deg, rgba(20,184,166,.10), rgba(99,102,241,.06));
  border-radius: 18px; margin-bottom: 18px; text-align: center;
}
.vic-hero .kicker {
  color: var(--vic-teal); font-size: .74rem; font-weight: 700;
  letter-spacing: .12em; text-transform: uppercase;
}
.vic-hero h1 {
  margin: 8px 0 6px; font-size: 2rem; font-weight: 800;
  letter-spacing: -.01em; line-height: 1.2;
}
.vic-hero p {
  margin: 0 auto; opacity: .82; font-size: .95rem;
  max-width: 640px; line-height: 1.55;
}

/* ---------- Chips ---------- */
.vic-strip {
  display: flex; flex-wrap: wrap; gap: 8px;
  margin: .2rem 0 1.5rem; justify-content: center;
}
.vic-chip {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 5px 12px; border-radius: 999px;
  font-size: .74rem; font-weight: 600; letter-spacing: .03em;
  border: 1px solid var(--vic-line); background: var(--vic-soft);
}
.vic-chip.accent {
  border-color: rgba(20,184,166,.48);
  background: linear-gradient(135deg, rgba(20,184,166,.16), rgba(99,102,241,.14));
}

/* ---------- Section label ---------- */
.vic-group {
  position: relative; margin: 1.3rem 0 .55rem; padding-left: 12px;
  font-weight: 700; font-size: .76rem; letter-spacing: .1em;
  text-transform: uppercase; opacity: .85;
}
.vic-group:first-of-type { margin-top: .2rem; }
.vic-group::before {
  content: ""; position: absolute; left: 0; top: 2px; bottom: 2px;
  width: 3px; border-radius: 3px;
  background: linear-gradient(180deg, var(--vic-teal), var(--vic-indigo));
}

/* ---------- Form card ---------- */
div[data-testid="stForm"] {
  border: 1px solid var(--vic-line); border-radius: 16px;
  padding: 1.1rem 1.1rem .5rem;
  background: linear-gradient(180deg, rgba(148,163,184,.05), rgba(148,163,184,.01));
}

/* ---------- Inputs ---------- */
label[data-testid="stWidgetLabel"] p { font-weight: 600; font-size: .82rem; opacity: .9; }
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"] > div { border-radius: 10px !important; }
div[data-baseweb="input"]:focus-within > div,
div[data-baseweb="select"]:focus-within > div,
div[data-baseweb="textarea"]:focus-within > div {
  border-color: var(--vic-teal) !important;
  box-shadow: 0 0 0 3px rgba(20,184,166,.2) !important;
}

/* ---------- Buttons ---------- */
.stFormSubmitButton > button,
.stDownloadButton > button,
.stButton > button { border-radius: 11px; font-weight: 600; }
.stFormSubmitButton > button[kind="primary"],
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, var(--vic-teal), var(--vic-indigo));
  border: 0; color: #fff;
  box-shadow: 0 12px 28px -18px rgba(20,184,166,.95);
  transition: transform .12s ease, filter .12s ease;
}
.stFormSubmitButton > button[kind="primary"]:hover,
.stButton > button[kind="primary"]:hover {
  transform: translateY(-1px); filter: brightness(1.06);
}
.stDownloadButton > button { border: 1px solid var(--vic-line); }

/* ---------- Surfaces ---------- */
[data-testid="stExpander"] { border: 1px solid var(--vic-line); border-radius: 12px; overflow: hidden; }
[data-testid="stDataFrame"] { border: 1px solid var(--vic-line); border-radius: 12px; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 12px; }

/* ---------- Profile header (project context) ---------- */
.vic-profile-head {
  padding: 16px 20px; border: 1px solid var(--vic-line); border-radius: 14px;
  background: linear-gradient(120deg, rgba(20,184,166,.08), rgba(99,102,241,.04));
  margin: 6px 0 14px;
  display: flex; align-items: center; justify-content: space-between;
  gap: 16px; flex-wrap: wrap;
}
.vic-profile-head .ph-left { min-width: 0; }
.vic-profile-head .ph-name {
  margin: 0 0 5px; font-weight: 800; font-size: 1.16rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.vic-profile-head .ph-meta {
  font-size: .8rem; opacity: .72;
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
}
.vic-profile-head .ph-meta .sep { opacity: .35; }
.vic-profile-head .ph-badge {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 8px 14px; border-radius: 12px;
  border: 1px solid var(--vic-line); background: var(--vic-soft);
  font-size: .82rem; font-weight: 700;
  font-variant-numeric: tabular-nums;
}
.vic-profile-head .ph-badge .lbl {
  font-size: .68rem; letter-spacing: .1em; text-transform: uppercase;
  opacity: .72; font-weight: 700;
}
.vic-profile-head .ph-badge .num {
  font-size: 1.1rem; letter-spacing: -.01em;
}

/* ---------- Revision badge ---------- */
.vic-rev {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 6px 12px; border-radius: 999px;
  font-size: .76rem; font-weight: 600;
  border: 1px solid rgba(5,150,105,.42); background: rgba(5,150,105,.10);
  color: #059669; margin-bottom: .6rem;
}
.vic-rev .sym { font-weight: 800; }
.vic-rev.new { border-color: rgba(20,184,166,.48); background: rgba(20,184,166,.14); color: #0f766e; }

/* ---------- Empty / info card ---------- */
.vic-empty {
  border: 1px dashed var(--vic-line); border-radius: 16px; padding: 34px 22px;
  text-align: center; background: var(--vic-soft);
}
.vic-empty h4 { margin: 0 0 8px; font-weight: 700; }
.vic-empty p { margin: 0; opacity: .72; font-size: .88rem; }

/* ---------- Rule ---------- */
.vic-rule { height: 1px; background: var(--vic-line); margin: 1.5rem 0 1rem; }
</style>
        """,
        unsafe_allow_html=True,
    )


# ── Helpers ─────────────────────────────────────────────────────────────────
def fmt_date(iso: str | None) -> str:
    """ISO-8601 UTC timestamp → unambiguous display (W3C date-time convention)."""
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y · %H:%M UTC")
    except (ValueError, TypeError):
        return str(iso)


def chip(text: str, accent: bool = False) -> str:
    cls = "vic-chip accent" if accent else "vic-chip"
    return f'<span class="{cls}">{html.escape(str(text))}</span>'


def group(title: str) -> None:
    st.markdown(f'<div class="vic-group">{html.escape(title)}</div>', unsafe_allow_html=True)


def rule() -> None:
    st.markdown('<div class="vic-rule"></div>', unsafe_allow_html=True)


inject_css()

# ── Hero (centered) ─────────────────────────────────────────────────────────
st.markdown(
    '<div class="vic-hero">'
    '<div class="kicker">GAGS 3.0 · Venture intelligence</div>'
    '<h1>Venture profile intelligence</h1>'
    '<p>Define the product, customers, business model, market, and commercial '
    'maturity in one persistent venture record.</p>'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="vic-strip">'
    + chip("Project-scoped", accent=True)
    + chip("Versioned profile")
    + chip("Persistent record")
    + chip("WCAG 2.2 AA aligned")
    + "</div>",
    unsafe_allow_html=True,
)

# ── Database / project selection ───────────────────────────────────────────
DB = database_path()

try:
    ventures = [p for p in list_projects(DB) if p["project_type"] == "venture"]
except (OSError, Exception) as exc:
    st.error(f"Unable to open workspace database: {exc}")
    st.stop()

if not ventures:
    st.markdown(
        '<div class="vic-empty"><h4>No active venture</h4>'
        '<p>Create or restore a venture in the GAGS Workspace first.</p></div>',
        unsafe_allow_html=True,
    )
    st.caption(f"Database: {DB}")
    st.stop()

by_id = {p["id"]: p for p in ventures}
choose_venture(st, ventures, 'gags_profile_project')
project_id = st.selectbox(
    "Active venture",
    list(by_id),
    format_func=lambda pid: (
        f"{by_id[pid]['name']} · "
        f"{by_id[pid].get('category') or 'Uncategorized'}"
    ),
    key="gags_profile_project",
    on_change=commit_venture_selection,
    args=(st, 'gags_profile_project'),
)
st.session_state['gags_selected_project'] = project_id
st.session_state['gags_profile_project__last_global'] = project_id

project = by_id[project_id]
saved = get_venture_profile(DB, project_id)
revision = saved["revision"] if saved else 0
values = saved["profile"] if saved else {f: "" for f in FIELDS}

# ── Profile header (context card) ──────────────────────────────────────────
category_label = project.get("category") or "Uncategorized"
meta_line = (
    f'<span>Project ID {html.escape(str(project_id))}</span>'
    f'<span class="sep">·</span>'
    f'<span>Category: {html.escape(category_label)}</span>'
)
st.markdown(
    f'<div class="vic-profile-head">'
    f'<div class="ph-left">'
    f'<div class="ph-name">{html.escape(str(project["name"]))}</div>'
    f'<div class="ph-meta">{meta_line}</div>'
    f'</div>'
    f'<div class="ph-badge">'
    f'<span class="lbl">Revision</span>'
    f'<span class="num">{revision}</span>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# ── 01 · Problem & customer ────────────────────────────────────────────────
with st.form(f"venture_profile_{project_id}"):
    group("01 · Problem and customer")
    st.caption(
        "Declare the underlying problem, target customers, and geographic market. "
        "These are descriptive inputs, not validated demand evidence."
    )
    a, b = st.columns(2)
    with a:
        problem = st.text_area(
            "Customer problem",
            values["problem_statement"],
            height=125,
            placeholder="e.g. Smallholder farmers in northern Nigeria lose 30% of harvest "
                        "to post-harvest spoilage due to poor cold-chain access.",
        )
        customers = st.text_area(
            "Target customer segments",
            values["target_customers"],
            height=125,
            placeholder="e.g. Smallholder maize and tomato farmers; aggregation cooperatives; "
                        "off-taker food processors.",
        )
    with b:
        solution = st.text_area(
            "Proposed product or solution",
            values["proposed_solution"],
            height=125,
            placeholder="e.g. Solar-powered modular cold-storage units leased via agent network.",
        )
        market = st.text_input(
            "Geographic market",
            values["geographic_market"],
            placeholder="e.g. Abuja, Nigeria; expansion across West Africa",
        )

    group("02 · Commercial model")
    st.caption(
        "Select the operating model that best matches the venture. "
        "‘Not specified’ is allowed and does not block saving."
    )

    def choose(label: str, options, value: str) -> str:
        opts = ["Not specified"] + list(options)
        return st.selectbox(
            label,
            opts,
            index=opts.index(value) if value in opts else 0,
        )

    c, d, e = st.columns(3)
    with c:
        model = choose("Business model", BUSINESS_MODELS, values["business_model"])
    with d:
        product = choose("Product type", PRODUCT_TYPES, values["product_type"])
    with e:
        stage = choose("Development stage", STAGES, values["development_stage"])

    f, g = st.columns(2)
    with f:
        revenue = st.text_area(
            "Revenue model and pricing notes",
            values["revenue_model_notes"],
            height=110,
            placeholder="e.g. Monthly subscription per active farmer; commission on "
                        "off-take transactions.",
        )
        channels = st.text_area(
            "Distribution and customer acquisition",
            values["distribution_channels"],
            height=110,
            placeholder="e.g. Village agent network; cooperative partnerships; "
                        "field demonstrations.",
        )
    with g:
        assumptions = st.text_area(
            "Critical assumptions to validate",
            values["key_assumptions"],
            height=110,
            placeholder="e.g. Willingness-to-pay ≥ ₦3,000/month; agent density of 1 per "
                        "50 farmers.",
        )
        regulatory = st.text_area(
            "Regulatory and operational considerations",
            values["regulatory_considerations"],
            height=110,
            placeholder="e.g. NAFDAC certification for cold-chain compliance; import "
                        "duties on solar components.",
        )

    submit = st.form_submit_button(
        "Save venture profile",
        type="primary",
        use_container_width=True,
    )

# ── Save handler ───────────────────────────────────────────────────────────
if submit:
    payload = dict(
        problem_statement=problem,
        proposed_solution=solution,
        target_customers=customers,
        geographic_market=market,
        business_model="" if model == "Not specified" else model,
        product_type="" if product == "Not specified" else product,
        development_stage="" if stage == "Not specified" else stage,
        revenue_model_notes=revenue,
        distribution_channels=channels,
        key_assumptions=assumptions,
        regulatory_considerations=regulatory,
    )
    try:
        new_revision = save_venture_profile(
            DB, project_id, payload, expected_revision=revision,
        )
        st.markdown(
            f'<div class="vic-rev new"><span class="sym">✓</span>'
            f'Venture profile saved as revision {new_revision}.</div>',
            unsafe_allow_html=True,
        )
        st.rerun()
    except (ValueError, OSError) as exc:
        st.error(str(exc))

# ── 03 · Profile version history ───────────────────────────────────────────
rule()
group("03 · Profile version history")

history = list_profile_history(DB, project_id)
if history:
    rows = []
    for entry in history:
        if isinstance(entry, dict):
            rows.append({
                "Revision": entry.get("revision", "—"),
                "Saved (UTC)": fmt_date(entry.get("created_at") or entry.get("saved_at")),
                "Author": entry.get("author") or entry.get("saved_by") or "—",
                "Changed fields": entry.get("changed_fields") or "—",
            })
        else:
            rows.append({"Revision": str(entry)})

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Each save creates a new revision. Previous revisions are retained and "
        "never overwritten — the audit trail is preserved for review."
    )
else:
    st.markdown(
        '<div class="vic-empty"><h4>No saved profile versions yet</h4>'
        '<p>Complete the form above and select <strong>Save venture profile</strong> '
        'to create the first revision.</p></div>',
        unsafe_allow_html=True,
    )

# ── 04 · Scope note ───────────────────────────────────────────────────────
rule()
with st.expander("Scope and limitations of this profile"):
    st.markdown(
        """
**Declared context, not validated evidence.** The fields on this page record
what the venture team **declares** about the problem, customer, model, and
market. They are not:

- validated evidence of customer demand,
- an independent market-size estimate,
- a projection of profitability or cash generation,
- a substitute for the financial assessment in the VIC pages.

**How this profile is used downstream.** The VIC pages and the integrated
commercial screening consume this profile as context — for example, to
pre-populate the commercial model with the declared revenue mechanism, to
qualify the evidence confidence scoring, and to attach reviewer notes to the
saved report payloads.

**Versioning.** Every save creates an immutable revision. Revisions are
linked by project ID, so a venture's profile history survives archiving,
restoration, and downstream assessment regeneration.

**Boundary.** Anything that affects a decision should be traced back to a
specific revision of this profile in the report exports, so a reviewer can
reconstruct exactly what was declared at the time of assessment.
        """
    )