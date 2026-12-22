"""GAGS 3.0 project workspace — standards-aligned venture creation and saved assessments.

Aligned to:
  • ICAEW Financial Modelling Code (clear separation of inputs/outputs/administration)
  • FAST Standard (documented purpose, no hidden logic)
  • WCAG 2.2 AA (non-colour encoding on status, contrast, focus states)
  • ISO 8601 timestamps; semantic markup for the project header

Design system: imported from gags_ui_styles — do not redeclare tokens or
generic components here. Page-specific CSS (overview panel, enhanced project
header, report tiles, archive card, tabs) stays below.

Drop-in replacement for pages/00_GAGS_Workspace.py. Requires the existing
Sprint 1–2 gags_platform.workspace and Sprint 3 VIC workflow service.
"""
from __future__ import annotations

import html
import json
import sqlite3
from datetime import datetime, timezone

import streamlit as st

from gags_ui_styles import chip_row, group, hero, inject, rule, status_pill
from gags_vic.workflow.venture_sync import database_path
from gags_platform.workspace import (
    create_project, get_project, init_db, latest_reports, list_events,
    list_projects, list_reports, set_project_status, update_project_category,
)

# ── Page shell ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="GAGS | Project Workspace",
    page_icon="📁",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject()  # shared design system: tokens, hero, cards, widget overrides

REPORT_TYPES = ("financial", "market", "assumption", "competition", "integrated")
CORE_REPORTS = ("financial", "market", "assumption", "competition")
CATEGORIES = (
    "Software / SaaS", "AI / Machine Learning", "Cybersecurity", "Data Analytics",
    "Hardware / Embedded Systems", "IoT / Smart Devices", "Robotics / Automation",
    "Agriculture / AgriTech", "Food Processing", "Healthcare / HealthTech",
    "Biotechnology / MedTech", "Education / EdTech", "Financial Services / FinTech",
    "Energy / ClimateTech", "Renewable Energy", "Environmental Technology",
    "Manufacturing", "Construction / PropTech", "Transportation / Logistics",
    "E-commerce / Retail", "Media / Creative Industries", "Telecommunications",
    "Space Technology / Geospatial", "Tourism / Hospitality", "Professional Services",
    "Social Enterprise / Nonprofit", "Public Sector / GovTech", "Other",
)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE-SPECIFIC CSS — only components that are unique to this page.
# Everything else (tokens, hero, chips, KPI cards, status pills, form widgets,
# buttons, expanders, alerts) comes from inject().
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
/* ── Workspace overview panel ──────────────────────────────────────────── */
.vic-overview {
  position: relative; overflow: hidden;
  padding: 24px 26px 20px; border-radius: 18px;
  border: 1px solid var(--vic-line);
  background:
    radial-gradient(circle at 100% 0%, rgba(99,102,241,.10), transparent 55%),
    radial-gradient(circle at 0% 100%, rgba(20,184,166,.10), transparent 55%),
    linear-gradient(180deg, rgba(20,184,166,.04), rgba(99,102,241,.025));
  box-shadow: 0 16px 40px -28px rgba(15,23,42,.9);
}
.vic-overview::before {
  content: ""; position: absolute; inset: 0;
  background-image: radial-gradient(circle at 1px 1px, rgba(148,163,184,.12) 1px, transparent 0);
  background-size: 22px 22px;
  opacity: .35; pointer-events: none;
}
.vic-overview > * { position: relative; z-index: 1; }
.vic-overview .ov-top {
  display: flex; align-items: flex-start; justify-content: space-between; gap: 14px;
}
.vic-overview .ov-kicker {
  font-size: .68rem; letter-spacing: .11em; text-transform: uppercase;
  font-weight: 700; opacity: .72;
}
.vic-overview .ov-total {
  font-size: 2.5rem; font-weight: 800; line-height: 1;
  margin: 8px 0 3px; letter-spacing: -.03em;
  font-variant-numeric: tabular-nums;
}
.vic-overview .ov-total-label {
  font-size: .82rem; opacity: .68; font-weight: 500;
}
.vic-overview .ov-live {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 6px 12px; border-radius: 999px;
  border: 1px solid rgba(5,150,105,.42);
  background: rgba(5,150,105,.10);
  color: var(--vic-good); font-size: .7rem;
  font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
  white-space: nowrap;
}
.vic-overview .ov-live .pulse {
  width: 7px; height: 7px; border-radius: 50%;
  background: currentColor;
  box-shadow: 0 0 0 3px rgba(5,150,105,.24);
}
.vic-overview .ov-divider {
  height: 1px; background: var(--vic-line); margin: 16px 0 14px;
}
.vic-overview .ov-grid {
  display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px;
}
.vic-overview .ov-cell .num {
  font-size: 1.3rem; font-weight: 800; line-height: 1.2;
  letter-spacing: -.015em; font-variant-numeric: tabular-nums;
}
.vic-overview .ov-cell .cap {
  font-size: .66rem; letter-spacing: .08em; text-transform: uppercase;
  opacity: .66; margin-top: 4px; font-weight: 600;
}
.vic-overview .ov-completeness {
  margin-top: 18px; padding-top: 14px;
  border-top: 1px dashed var(--vic-line);
}
.vic-overview .ov-completeness-head {
  display: flex; justify-content: space-between; align-items: baseline;
  margin-bottom: 8px;
}
.vic-overview .ov-completeness-label {
  font-size: .68rem; letter-spacing: .08em; text-transform: uppercase;
  opacity: .68; font-weight: 700;
}
.vic-overview .ov-completeness-value {
  font-size: 1rem; font-weight: 800; letter-spacing: -.01em;
  font-variant-numeric: tabular-nums;
}
.vic-overview .ov-completeness-bar {
  height: 6px; border-radius: 3px; overflow: hidden;
  background: rgba(148,163,184,.18);
}
.vic-overview .ov-completeness-fill {
  height: 100%; border-radius: 3px;
  background: linear-gradient(90deg, var(--vic-teal), var(--vic-indigo));
  transition: width .5s ease;
}
.vic-overview .ov-completeness-sub {
  font-size: .72rem; opacity: .6; margin-top: 7px;
}
.vic-overview .ov-foot {
  margin-top: 16px; padding-top: 12px;
  border-top: 1px dashed var(--vic-line);
  font-size: .78rem; opacity: .7; line-height: 1.5;
}

/* ── Enhanced project header ───────────────────────────────────────────── */
.vic-ph-enhanced {
  position: relative; overflow: hidden;
  padding: 22px 24px 20px; border-radius: 16px;
  border: 1px solid var(--vic-line);
  background:
    radial-gradient(circle at 100% 0%, rgba(99,102,241,.08), transparent 50%),
    linear-gradient(120deg, rgba(20,184,166,.06), rgba(99,102,241,.03));
  margin: 8px 0 16px;
}
.vic-ph-enhanced .ph-row {
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 16px; flex-wrap: wrap;
}
.vic-ph-enhanced .ph-left { min-width: 0; flex: 1; }
.vic-ph-enhanced .ph-title {
  margin: 0 0 6px; font-weight: 800; font-size: 1.3rem;
  letter-spacing: -.01em; line-height: 1.25;
}
.vic-ph-enhanced .ph-meta {
  font-size: .78rem; opacity: .68;
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
}
.vic-ph-enhanced .ph-meta .sep { opacity: .35; }
.vic-ph-enhanced .ph-badges {
  display: flex; gap: 6px; flex-wrap: wrap;
  align-items: flex-start; flex-shrink: 0;
}
.vic-ph-enhanced .ph-badge {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 5px 11px; border-radius: 999px;
  font-size: .7rem; font-weight: 700; letter-spacing: .04em;
  text-transform: uppercase;
  border: 1px solid var(--vic-line); background: rgba(255,255,255,.5);
  white-space: nowrap;
}
.vic-ph-enhanced .ph-badge.accent {
  border-color: rgba(20,184,166,.42);
  background: rgba(20,184,166,.10);
  color: var(--vic-teal);
}
.vic-ph-enhanced .ph-desc {
  margin: 12px 0 0; font-size: .9rem; opacity: .82;
  line-height: 1.55; white-space: pre-wrap;
}
.vic-ph-enhanced .ph-progress {
  display: flex; align-items: center; gap: 12px;
  margin-top: 16px; padding-top: 14px;
  border-top: 1px dashed var(--vic-line);
}
.vic-ph-enhanced .ph-progress .bar {
  flex: 1; height: 5px; border-radius: 3px;
  background: rgba(148,163,184,.18); overflow: hidden;
}
.vic-ph-enhanced .ph-progress .fill {
  height: 100%; border-radius: 3px;
  background: linear-gradient(90deg, var(--vic-teal), var(--vic-indigo));
  transition: width .4s ease;
}
.vic-ph-enhanced .ph-progress .label {
  font-size: .7rem; font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase;
  opacity: .68; white-space: nowrap;
  font-variant-numeric: tabular-nums;
}

/* ── Report status grid ────────────────────────────────────────────────── */
.vic-status-grid { margin-top: 4px; }

/* ── Report download tiles ─────────────────────────────────────────────── */
.vic-report-tile {
  padding: 14px 16px; border-radius: 12px;
  border: 1px solid var(--vic-line);
  background: linear-gradient(180deg, var(--vic-soft), rgba(148,163,184,.02));
  margin-bottom: 10px;
  display: flex; align-items: center; justify-content: space-between;
  gap: 14px;
  transition: border-color .15s ease, transform .15s ease, box-shadow .15s ease;
}
.vic-report-tile:hover {
  border-color: rgba(20,184,166,.42);
  transform: translateY(-1px);
  box-shadow: 0 8px 20px -14px rgba(20,184,166,.6);
}
.vic-report-tile .rt-icon {
  width: 36px; height: 36px; border-radius: 10px; flex-shrink: 0;
  background: linear-gradient(135deg, rgba(20,184,166,.16), rgba(99,102,241,.10));
  display: flex; align-items: center; justify-content: center;
  font-size: 1rem; font-weight: 800; color: var(--vic-teal);
}
.vic-report-tile .rt-body { flex: 1; min-width: 0; }
.vic-report-tile .rt-name {
  font-weight: 700; font-size: .92rem; margin-bottom: 3px;
  letter-spacing: -.005em;
}
.vic-report-tile .rt-sub {
  font-size: .72rem; opacity: .66;
  font-variant-numeric: tabular-nums;
}

/* ── Enhanced archive card ─────────────────────────────────────────────── */
.vic-archive {
  padding: 20px 22px; border-radius: 16px;
  border: 1px solid var(--vic-line);
  background:
    repeating-linear-gradient(135deg,
      rgba(148,163,184,.035) 0px,
      rgba(148,163,184,.035) 10px,
      transparent 10px,
      transparent 20px),
    linear-gradient(180deg, var(--vic-soft), rgba(148,163,184,.02));
  margin-bottom: 14px;
  display: flex; align-items: center; gap: 16px;
}
.vic-archive .arc-icon {
  width: 42px; height: 42px; border-radius: 12px; flex-shrink: 0;
  background: rgba(148,163,184,.18);
  display: flex; align-items: center; justify-content: center;
  font-size: 1.15rem; opacity: .72;
}
.vic-archive .arc-body { flex: 1; min-width: 0; }
.vic-archive .arc-title {
  font-weight: 800; font-size: 1rem; margin-bottom: 5px;
  letter-spacing: -.005em;
}
.vic-archive .arc-meta {
  font-size: .76rem; opacity: .68;
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
}
.vic-archive .arc-meta .sep { opacity: .35; }

/* ── Enhanced empty state ──────────────────────────────────────────────── */
.vic-empty-rich {
  padding: 44px 28px; border-radius: 18px;
  border: 1px dashed var(--vic-line);
  background: linear-gradient(180deg, var(--vic-soft), rgba(148,163,184,.02));
  text-align: center;
}
.vic-empty-rich .icon {
  display: inline-flex; align-items: center; justify-content: center;
  width: 56px; height: 56px; border-radius: 16px;
  background: linear-gradient(135deg, rgba(20,184,166,.14), rgba(99,102,241,.10));
  margin: 0 auto 16px;
  font-size: 1.55rem;
}
.vic-empty-rich h4 {
  margin: 0 0 8px; font-weight: 800; font-size: 1.06rem;
  letter-spacing: -.005em;
}
.vic-empty-rich p {
  margin: 0 auto; max-width: 400px;
  opacity: .72; font-size: .9rem; line-height: 1.55;
}

/* ── Tab polish (page-scoped refinement on top of shared tabs) ─────────── */
.stTabs [data-baseweb="tab"] {
  transition: background .12s ease;
  border-radius: 10px 10px 0 0;
}
.stTabs [data-baseweb="tab"]:hover {
  background: var(--vic-soft);
}
.stTabs [aria-selected="true"] {
  background: var(--vic-soft);
}
</style>
    """,
    unsafe_allow_html=True,
)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE-LOCAL HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def fmt_int(n: int) -> str:
    return f"{n:,}"


def fmt_date(iso: str | None) -> str:
    """ISO-8601 UTC timestamp → unambiguous display (W3C date-time convention)."""
    if not iso:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y · %H:%M UTC")
    except (ValueError, TypeError):
        return str(iso)


def days_since(iso: str | None) -> int:
    """Whole days since an ISO-8601 timestamp, or 0 if unparsable."""
    if not iso:
        return 0
    try:
        dt = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0, (datetime.now(timezone.utc) - dt).days)
    except (ValueError, TypeError):
        return 0


def rich_empty(icon: str, title: str, body: str) -> None:
    """Enhanced empty state with icon tile."""
    st.markdown(
        f'<div class="vic-empty-rich">'
        f'<div class="icon">{icon}</div>'
        f'<h4>{html.escape(title)}</h4>'
        f'<p>{html.escape(body)}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


def overview_panel(
    total: int,
    ventures: int,
    investigations: int,
    reports: int,
    completeness: float,
    core_saved_total: int,
    core_possible_total: int,
    latest_activity: str | None,
) -> None:
    """Render the enriched workspace overview panel."""
    foot = (
        f"Latest activity: {html.escape(latest_activity)}"
        if latest_activity else
        "No activity recorded yet across the workspace."
    )
    pct = int(round(completeness * 100))
    sub_label = (
        f"{core_saved_total} of {core_possible_total} core reports captured across "
        f"{ventures} venture{'s' if ventures != 1 else ''}."
        if core_possible_total else
        "No venture assessments have started yet."
    )
    st.markdown(
        f'<div class="vic-overview">'
        f'<div class="ov-top">'
        f'  <div>'
        f'    <div class="ov-kicker">Workspace overview</div>'
        f'    <div class="ov-total">{fmt_int(total)}</div>'
        f'    <div class="ov-total-label">Total active projects in this workspace</div>'
        f'  </div>'
        f'  <div class="ov-live"><span class="pulse"></span>Live</div>'
        f'</div>'
        f'<div class="ov-divider"></div>'
        f'<div class="ov-grid">'
        f'  <div class="ov-cell"><div class="num">{fmt_int(ventures)}</div>'
        f'    <div class="cap">Ventures</div></div>'
        f'  <div class="ov-cell"><div class="num">{fmt_int(investigations)}</div>'
        f'    <div class="cap">Investigations</div></div>'
        f'  <div class="ov-cell"><div class="num">{fmt_int(reports)}</div>'
        f'    <div class="cap">Report versions</div></div>'
        f'</div>'
        f'<div class="ov-completeness">'
        f'  <div class="ov-completeness-head">'
        f'    <span class="ov-completeness-label">Assessment completeness</span>'
        f'    <span class="ov-completeness-value">{pct}%</span>'
        f'  </div>'
        f'  <div class="ov-completeness-bar">'
        f'    <div class="ov-completeness-fill" style="width:{pct}%"></div>'
        f'  </div>'
        f'  <div class="ov-completeness-sub">{sub_label}</div>'
        f'</div>'
        f'<div class="ov-foot">{foot}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def enhanced_project_header(
    name: str,
    kind: str,
    category: str | None,
    description: str,
    created_at: str | None,
    project_id: str,
    core_saved: int,
    is_venture: bool,
) -> None:
    """Rich project header with badges and, for ventures, a report progress bar."""
    days = days_since(created_at)
    meta_bits = [
        f"Project ID {html.escape(str(project_id))}",
        f"Created {fmt_date(created_at)}",
        f"{days} day{'s' if days != 1 else ''} active",
    ]
    meta_line = '<span class="sep">·</span>'.join(meta_bits)

    badges = [f'<span class="ph-badge accent">{html.escape(kind)}</span>']
    if category:
        badges.append(f'<span class="ph-badge">{html.escape(category)}</span>')

    progress_html = ""
    if is_venture:
        pct = int(round(core_saved / len(CORE_REPORTS) * 100))
        progress_html = (
            f'<div class="ph-progress">'
            f'<div class="bar"><div class="fill" style="width:{pct}%"></div></div>'
            f'<div class="label">{core_saved} / {len(CORE_REPORTS)} core reports</div>'
            f'</div>'
        )

    st.markdown(
        f'<div class="vic-ph-enhanced">'
        f'  <div class="ph-row">'
        f'    <div class="ph-left">'
        f'      <h3 class="ph-title">{html.escape(name)}</h3>'
        f'      <div class="ph-meta">{meta_line}</div>'
        f'    </div>'
        f'    <div class="ph-badges">{"".join(badges)}</div>'
        f'  </div>'
        f'  <div class="ph-desc">{html.escape(description)}</div>'
        f'  {progress_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def report_tile(rtype: str, meta_line: str, icon: str) -> str:
    """Styled tile used above the download button in the Reports tab."""
    return (
        f'<div class="vic-report-tile">'
        f'<div class="rt-icon">{icon}</div>'
        f'<div class="rt-body">'
        f'  <div class="rt-name">{html.escape(rtype.title())}</div>'
        f'  <div class="rt-sub">{html.escape(meta_line)}</div>'
        f'</div>'
        f'</div>'
    )


def archive_card(name: str, meta_bits: list[str]) -> None:
    """Enhanced archive card with icon tile."""
    meta_line = '<span class="sep">·</span>'.join(
        f'<span>{html.escape(b)}</span>' for b in meta_bits
    )
    st.markdown(
        f'<div class="vic-archive">'
        f'<div class="arc-icon">⏸</div>'
        f'<div class="arc-body">'
        f'  <div class="arc-title">{html.escape(name)}</div>'
        f'  <div class="arc-meta">{meta_line}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# HERO + CHIPS
# ══════════════════════════════════════════════════════════════════════════════
hero(
    "GAGS 3.0 · Project workspace",
    "Research & venture intelligence",
    "Create ventures, connect evidence, and review saved assessments in one workspace.",
)

chip_row(
    "Ventures + investigations",
    "Versioned reports",
    "Reproducible exports",
    "WCAG 2.2 AA aligned",
)


# ══════════════════════════════════════════════════════════════════════════════
# DATABASE
# ══════════════════════════════════════════════════════════════════════════════
DB = database_path()

try:
    init_db(DB)
    projects = list_projects(DB)
    archived_projects = [
        p for p in list_projects(DB, include_archived=True)
        if p["status"] == "archived"
    ]
except (OSError, sqlite3.Error) as exc:
    st.error("The workspace database could not be opened. Venture creation is unavailable.")
    st.code(f"Database: {DB}\nError: {exc}")
    st.info(
        "Check that the project folder is writable and that "
        "`GAGS_WORKSPACE_DB` points to a writable location."
    )
    st.stop()

flash = st.session_state.pop("gags_workspace_flash", None)
if flash:
    st.success(flash)


# ══════════════════════════════════════════════════════════════════════════════
# 01 · CREATE VENTURE + OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
left, right = st.columns([1.35, 1], gap="large")

with left:
    group("Create a venture")
    st.caption(
        "Start here. The venture is saved to the workspace database immediately "
        "and can be linked to assessments."
    )
    # Category is outside the form so selecting Other reveals the custom
    # category input on the next rerun without resetting other fields.
    new_category = st.selectbox(
        "Venture category *",
        CATEGORIES,
        key="gags_new_venture_category",
    )
    with st.form("gags_create_venture", clear_on_submit=True):
        venture_name = st.text_input(
            "Venture / product name *",
            placeholder="e.g. AgroTrack Precision Agriculture",
        )
        custom_category = ""
        if new_category == "Other":
            custom_category = st.text_input(
                "Specify other category *",
                placeholder="e.g. Marine Technology",
                help="Enter the industry or venture category not listed above.",
            )
        venture_description = st.text_area(
            "Product description",
            placeholder="Describe the customer, problem and proposed solution.",
            height=100,
        )
        create_venture = st.form_submit_button(
            "Create venture", type="primary", use_container_width=True,
        )
    if create_venture:
        selected_category = (
            custom_category.strip() if new_category == "Other" else new_category
        )
        if not selected_category:
            st.error("Please enter the name of the other venture category.")
        elif len(selected_category) > 100:
            st.error("Category name must be 100 characters or fewer.")
        else:
            try:
                project_id = create_project(
                    DB, venture_name, "venture", venture_description.strip(),
                    category=selected_category,
                )
                st.session_state["gags_selected_project"] = project_id
                st.session_state["gags_workspace_project_selector"] = project_id
                st.session_state["gags_workspace_flash"] = (
                    f"Venture '{venture_name.strip()}' created in category "
                    f"'{selected_category}'."
                )
                st.rerun()
            except ValueError as exc:
                st.error(f"Cannot create venture: {exc}")
            except (OSError, sqlite3.Error) as exc:
                st.error(f"Database write failed: {exc}")

with right:
    group("Workspace overview")
    ventures = [p for p in projects if p["project_type"] == "venture"]
    investigations = [p for p in projects if p["project_type"] == "ai_investigation"]
    report_versions = sum(len(list_reports(DB, p["id"])) for p in projects)

    # Assessment completeness = (saved core reports across ventures) / (4 * ventures)
    core_saved_total = 0
    for p in ventures:
        saved_types = latest_reports(DB, p["id"])
        core_saved_total += sum(1 for r in CORE_REPORTS if r in saved_types)
    core_possible_total = len(ventures) * len(CORE_REPORTS)
    completeness = (
        core_saved_total / core_possible_total if core_possible_total else 0.0
    )

    # Latest activity across all projects
    latest_activity = None
    latest_ts = None
    for p in projects:
        events = list_events(DB, p["id"])
        if events:
            top = max(events, key=lambda e: e["created_at"])
            if latest_ts is None or top["created_at"] > latest_ts:
                latest_ts = top["created_at"]
                latest_activity = (
                    f"{top['event_type'].replace('_', ' ').title()} · "
                    f"{fmt_date(top['created_at'])}"
                )

    overview_panel(
        total=len(projects),
        ventures=len(ventures),
        investigations=len(investigations),
        reports=report_versions,
        completeness=completeness,
        core_saved_total=core_saved_total,
        core_possible_total=core_possible_total,
        latest_activity=latest_activity,
    )
    st.caption(
        "After creating a venture, open **Financial Viability** and select it from "
        "the active-venture menu."
    )

with st.expander("Create a scientific AI investigation instead"):
    st.caption(
        "Investigations are separate from ventures. They do not expose the VIC "
        "commercial-assessment workflow."
    )
    with st.form("gags_create_investigation", clear_on_submit=True):
        investigation_name = st.text_input("Investigation name *")
        investigation_description = st.text_area("Investigation description")
        create_investigation = st.form_submit_button("Create AI investigation")
    if create_investigation:
        try:
            project_id = create_project(
                DB, investigation_name, "ai_investigation", investigation_description
            )
            st.session_state["gags_selected_project"] = project_id
            st.session_state["gags_workspace_project_selector"] = project_id
            st.session_state["gags_workspace_flash"] = (
                "AI investigation created successfully."
            )
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
        except (OSError, sqlite3.Error) as exc:
            st.error(f"Database write failed: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# 02 · EXISTING PROJECTS
# ══════════════════════════════════════════════════════════════════════════════
rule()
group("Existing projects")

if not projects:
    rich_empty(
        "📁",
        "No active projects yet",
        "Create a venture or investigation above to start tracking assessments.",
    )
else:
    category_filters = sorted({
        p.get("category") or "Uncategorized"
        for p in projects if p["project_type"] == "venture"
    })
    filter_col, _ = st.columns([1, 2])
    with filter_col:
        filter_category = st.selectbox(
            "Filter ventures by category",
            ["All categories"] + category_filters,
            key="gags_category_filter",
        )
    if filter_category != "All categories":
        projects = [
            p for p in projects
            if p["project_type"] == "venture"
            and (p.get("category") or "Uncategorized") == filter_category
        ]

    if not projects:
        rich_empty(
            "🔍",
            "No projects match this filter",
            "Choose a different category or create a new venture above.",
        )
        st.stop()

    options = {p["id"]: p for p in projects}
    selected = st.session_state.get("gags_selected_project")
    if selected not in options:
        selected = projects[0]["id"]

    project_id = st.selectbox(
        "Select a project",
        list(options),
        index=list(options).index(selected),
        format_func=lambda pid: (
            f"{options[pid]['name']}  ·  "
            f"{options[pid]['project_type'].replace('_',' ').title()}"
        ),
        key="gags_workspace_project_selector",
    )
    st.session_state["gags_selected_project"] = project_id
    project = get_project(DB, project_id)

    is_venture = project["project_type"] == "venture"
    kind_label = project["project_type"].replace("_", " ").title()
    category_label = (
        project.get("category") or "Uncategorized" if is_venture else None
    )
    saved = latest_reports(DB, project_id) if is_venture else {}
    core_saved = (
        sum(1 for r in CORE_REPORTS if r in saved) if is_venture else 0
    )

    enhanced_project_header(
        name=project["name"],
        kind=kind_label,
        category=category_label,
        description=project["description"] or "No description provided.",
        created_at=project["created_at"],
        project_id=str(project_id),
        core_saved=core_saved,
        is_venture=is_venture,
    )

    # ── Tabbed workflow ────────────────────────────────────────────────────
    tab_flow, tab_reports, tab_history, tab_settings = st.tabs(
        ["Assessment workflow", "Reports", "History", "Settings"]
    )

    # ── TAB · Assessment workflow ──────────────────────────────────────────
    with tab_flow:
        if is_venture:
            group("Report status")
            st.caption(
                "Saved indicates a report version exists in the workspace — not "
                "independent verification or investment readiness."
            )
            status_cols = st.columns(len(REPORT_TYPES))
            for col, rtype in zip(status_cols, REPORT_TYPES):
                with col:
                    status_pill(
                        rtype.title(),
                        "good" if rtype in saved else "pending",
                    )

            group("Next actions")
            missing_core = [t for t in CORE_REPORTS if t not in saved]
            if not missing_core:
                st.success(
                    "All four core reports are saved. Integrated commercial "
                    "screening is enabled."
                )
                if st.button(
                    "Run integrated commercial screening",
                    type="primary",
                    use_container_width=True,
                ):
                    try:
                        from gags_vic.workflow.report_service import integrate_saved
                        _, _result = integrate_saved(DB, project_id)
                        st.session_state["gags_workspace_flash"] = (
                            "Integrated screening completed and saved."
                        )
                        st.rerun()
                    except (ValueError, TypeError, KeyError) as exc:
                        st.error(f"Screening rejected: {exc}")
            else:
                st.info(
                    "Integrated screening unlocks once all four core reports are "
                    f"saved. Missing: {', '.join(t.title() for t in missing_core)}."
                )
                st.caption(
                    "Open the **Financial Viability**, **Market Evidence**, "
                    "**Assumption Validation**, and **Competitive Intelligence** "
                    "tools to generate the remaining reports."
                )

            group("Import a legacy VIC JSON report")
            st.caption(
                "Schema is validated on import. Files above 5 MB are rejected. "
                "Imported reports are versioned, never overwritten."
            )
            with st.form("gags_legacy_report_import"):
                report_type = st.selectbox(
                    "Report category",
                    ("financial", "market", "assumption", "competition"),
                )
                uploaded = st.file_uploader("Report JSON", type=["json"])
                import_report = st.form_submit_button("Validate and save report")
            if import_report:
                try:
                    if uploaded is None:
                        raise ValueError("Select a JSON file first")
                    if uploaded.size > 5_000_000:
                        raise ValueError("JSON file exceeds the 5 MB limit")
                    report = json.loads(uploaded.getvalue().decode("utf-8"))
                    if not isinstance(report, dict):
                        raise ValueError("Report must contain a JSON object")
                    from gags_vic.workflow.report_service import save_assessment
                    save_assessment(DB, project_id, report_type, report)
                    st.session_state["gags_workspace_flash"] = (
                        "Report validated and saved as a new version."
                    )
                    st.rerun()
                except (ValueError, TypeError, KeyError, UnicodeError,
                        json.JSONDecodeError) as exc:
                    st.error(f"Import rejected: {exc}")
                except ImportError:
                    st.error(
                        "Sprint 3 workflow service is missing. "
                        "Install the Sprint 3 add-on before importing."
                    )
        else:
            st.info(
                "Scientific investigation selected. The VIC commercial workflow "
                "is available only for venture projects."
            )
            st.caption(
                "Use the **Research** pages to run and save investigation outputs."
            )

    # ── TAB · Reports ──────────────────────────────────────────────────────
    with tab_reports:
        reports = list_reports(DB, project_id)
        if reports:
            group("Latest versions")
            latest = latest_reports(DB, project_id)
            if latest:
                for rtype, data in latest.items():
                    version_info = next(
                        (r for r in reports if r["report_type"] == rtype),
                        None,
                    )
                    meta = (
                        f"Saved {fmt_date(version_info['created_at'])} · "
                        f"SHA-256 {version_info['sha256'][:12]}…"
                        if version_info else
                        "Saved version"
                    )
                    st.markdown(
                        report_tile(rtype, meta, "⬇"), unsafe_allow_html=True,
                    )
                    st.download_button(
                        f"Download {rtype.title()} JSON",
                        data=json.dumps(data, ensure_ascii=False, indent=2),
                        file_name=f"gags_{rtype}_report.json",
                        mime="application/json",
                        key=f"gags_export_{project_id}_{rtype}",
                        use_container_width=True,
                    )

            rule()
            group("Full version history")
            st.dataframe(
                [
                    {
                        "Report": r["report_type"].title(),
                        "Saved (UTC)": fmt_date(r["created_at"]),
                        "SHA-256": r["sha256"][:16] + "…",
                        "Version ID": r["id"],
                    }
                    for r in reports
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            rich_empty(
                "📄",
                "No reports saved yet",
                "Run an assessment in the VIC pages, or import a legacy JSON "
                "report from the Assessment workflow tab.",
            )

    # ── TAB · History ──────────────────────────────────────────────────────
    with tab_history:
        events = list_events(DB, project_id)
        if not events:
            rich_empty(
                "🕘",
                "No activity recorded",
                "Activity is logged automatically as you create assessments, "
                "save reports, edit categories, or archive the project.",
            )
        else:
            group(f"Activity log · {len(events)} event{'s' if len(events) != 1 else ''}")
            for event in events:
                st.write(
                    f"{fmt_date(event['created_at'])} — "
                    f"**{event['event_type'].replace('_', ' ').title()}** — "
                    f"{event['detail']}"
                )

    # ── TAB · Settings ─────────────────────────────────────────────────────
    with tab_settings:
        group("Venture category")
        if is_venture:
            category_choices = list(CATEGORIES)
            current = project.get("category") or ""
            default = current if current in category_choices else "Other"
            new_choice = st.selectbox(
                "Business category",
                category_choices,
                index=category_choices.index(default),
                key=f"edit_category_{project_id}",
            )
            custom = (
                st.text_input(
                    "Custom category",
                    value=current if default == "Other" else "",
                    key=f"edit_custom_{project_id}",
                )
                if new_choice == "Other" else ""
            )
            if st.button("Save category", key=f"save_category_{project_id}"):
                save_value = (
                    custom.strip() if new_choice == "Other" else new_choice
                )
                if not save_value:
                    st.error("Enter a custom category name first.")
                elif len(save_value) > 100:
                    st.error("Category name must be 100 characters or fewer.")
                else:
                    try:
                        update_project_category(DB, project_id, save_value)
                        st.session_state["gags_workspace_flash"] = (
                            "Venture category updated."
                        )
                        st.rerun()
                    except (ValueError, sqlite3.Error, OSError) as exc:
                        st.error(str(exc))
        else:
            st.caption("Categories are available for ventures only.")

        rule()
        group("Archive this project")
        st.warning(
            "Archiving removes the project from the active-project selector but "
            "preserves its records, activity history, and report versions."
        )
        if st.button("Archive selected project"):
            try:
                set_project_status(DB, project_id, "archived")
                st.session_state.pop("gags_selected_project", None)
                st.session_state.pop("gags_workspace_project_selector", None)
                st.session_state["gags_workspace_flash"] = "Project archived."
                st.rerun()
            except (ValueError, sqlite3.Error) as exc:
                st.error(str(exc))


# ══════════════════════════════════════════════════════════════════════════════
# 03 · ARCHIVED PROJECTS
# ══════════════════════════════════════════════════════════════════════════════
rule()
group("Archived projects")
st.caption(
    "Restore an archived project to resume its assessments. Reports and "
    "activity history are retained and never modified by archiving."
)

if archived_projects:
    archived_by_id = {p["id"]: p for p in archived_projects}
    archived_id = st.selectbox(
        "Select archived project",
        list(archived_by_id),
        format_func=lambda pid: (
            f"{archived_by_id[pid]['name']} · "
            f"{archived_by_id[pid]['project_type'].replace('_', ' ').title()}"
        ),
        key="gags_archived_project_selector",
    )
    archived = archived_by_id[archived_id]

    arc_bits = [
        f"Project ID {archived_id}",
        archived["project_type"].replace("_", " ").title(),
    ]
    arc_cat = archived.get("category")
    if arc_cat:
        arc_bits.append(f"Category: {arc_cat}")
    arc_bits.append(f"Created {fmt_date(archived['created_at'])}")
    archive_card(archived["name"], arc_bits)

    if st.button("Restore selected project", type="primary",
                 key="gags_restore_project"):
        try:
            set_project_status(DB, archived_id, "active")
            st.session_state.pop("gags_workspace_project_selector", None)
            st.session_state["gags_selected_project"] = archived_id
            st.session_state["gags_workspace_flash"] = (
                f"Restored '{archived['name']}' to active projects."
            )
            st.rerun()
        except (ValueError, sqlite3.Error, OSError) as exc:
            st.error(f"Could not restore project: {exc}")
else:
    rich_empty(
        "🗄️",
        "No archived projects",
        "Archived ventures and investigations will appear here for restoration.",
    )


# ══════════════════════════════════════════════════════════════════════════════
# 04 · DIAGNOSTICS
# ══════════════════════════════════════════════════════════════════════════════
with st.expander("Database diagnostics"):
    st.code(str(DB), language="text")
    st.caption(
        "Database exists: "
        + ("Yes" if DB.is_file() else "No")
        + " · Created automatically when this page loads successfully."
    )
    st.caption(
        "The data folder is relative to the project files, not necessarily "
        "your terminal working directory."
    )