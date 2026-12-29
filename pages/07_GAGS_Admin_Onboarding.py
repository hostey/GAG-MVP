"""GAGS Centre dashboard for expert verification and scoped assignments."""
from __future__ import annotations

from datetime import date
import json

import pandas as pd
import streamlit as st

from gags_assurance import submission_reports
from gags_platform.flow_ui import inject_workflow_style, inject_gags_white_style, render_hero
from gags_platform.identity import identity_key
from gags_platform.workspace import connect
from gags_vic.workflow import evidence_access as access
from gags_vic.workflow import expert_governance as experts
from gags_vic.workflow.venture_sync import database_path, inspect_database

# ══════════════════════════════════════════════════════════════════════════════
# DESIGN SYSTEM — white editorial surface, teal/indigo accent, hairline cards.
#
# Palette:
#   Ink        #0B1220   Primary text
#   Slate      #334155   Secondary text
#   Muted      #64748B   Tertiary / captions
#   Hairline   #E2E8F0   Borders, dividers
#   Hairline-2 #CBD5E1   Stronger borders
#   Paper      #FFFFFF   Surfaces (intentionally white)
#   Mist       #F8FAFC   Subtle wash
#   Teal       #0D9488   Primary accent
#   Teal Soft  #14B8A6   Accent glow
#   Indigo     #6366F1   Secondary accent
#   Emerald    #059669   Success
#   Amber      #F59E0B   Attention
#   Rose       #E11D48   Danger
#   Sky        #0EA5E9   Info
# ══════════════════════════════════════════════════════════════════════════════
_ADMIN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
  --g-ink:        #0B1220;
  --g-slate:      #334155;
  --g-muted:      #64748B;
  --g-hairline:   #E2E8F0;
  --g-hairline-2: #CBD5E1;
  --g-paper:      #FFFFFF;
  --g-mist:       #F8FAFC;
  --g-teal:       #0D9488;
  --g-teal-soft:  #14B8A6;
  --g-indigo:     #6366F1;
  --g-emerald:    #059669;
  --g-amber:      #F59E0B;
  --g-rose:       #E11D48;
  --g-sky:        #0EA5E9;

  --g-radius-sm:  8px;
  --g-radius-md:  12px;
  --g-radius-lg:  16px;

  --g-shadow-xs: 0 1px 2px rgba(15, 23, 42, 0.04);
  --g-shadow-sm: 0 4px 12px -2px rgba(15, 23, 42, 0.06), 0 2px 4px -2px rgba(15, 23, 42, 0.04);
  --g-shadow-md: 0 12px 28px -6px rgba(15, 23, 42, 0.08), 0 4px 10px -4px rgba(15, 23, 42, 0.04);
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  color: var(--g-ink);
  -webkit-font-smoothing: antialiased;
}

/* ── White canvas ──────────────────────────────────────────────────────── */
.stApp, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(1200px 420px at 50% -8%, rgba(20, 184, 166, 0.06), transparent 65%),
    #FFFFFF;
}
[data-testid="stHeader"] {
  background: rgba(255, 255, 255, 0.85) !important;
  backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--g-hairline);
}
.block-container {
  max-width: 1180px !important;
  padding-top: 2rem !important;
  padding-bottom: 4rem !important;
}

/* ── Typography ────────────────────────────────────────────────────────── */
h1, h2, h3, h4 {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  letter-spacing: -0.02em;
  color: var(--g-ink);
}
p, li, label { color: var(--g-slate); }
[data-testid="stCaptionContainer"] { color: var(--g-muted) !important; }
hr { border-color: var(--g-hairline); margin: 1.5rem 0; }

/* ── Section headings via st.markdown("### ...") ───────────────────────── */
[data-testid="stMarkdownContainer"] h3 {
  font-size: 1.25rem !important;
  font-weight: 800 !important;
  letter-spacing: -0.02em;
  margin: 2rem 0 0.75rem !important;
  padding-bottom: 0.65rem;
  border-bottom: 1px solid var(--g-hairline);
  color: var(--g-ink);
}
[data-testid="stMarkdownContainer"] h4 {
  font-size: 1.05rem !important;
  font-weight: 800 !important;
  letter-spacing: -0.01em;
  margin: 0 0 0.5rem !important;
  color: var(--g-ink);
}

/* ── Step cards (st.container(border=True) inside columns) ─────────────── */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--g-paper) !important;
  border-color: var(--g-hairline) !important;
  border-radius: var(--g-radius-md) !important;
  box-shadow: var(--g-shadow-xs) !important;
}

/* ── KPI metrics ───────────────────────────────────────────────────────── */
[data-testid="stMetric"] {
  background: var(--g-paper);
  border: 1px solid var(--g-hairline);
  border-radius: var(--g-radius-md);
  padding: 16px 18px;
  box-shadow: var(--g-shadow-xs);
}
[data-testid="stMetricLabel"] {
  font-size: 0.66rem !important;
  font-weight: 700 !important;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--g-muted) !important;
}
[data-testid="stMetricValue"] {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
  font-size: 1.6rem !important;
  font-weight: 800 !important;
  color: var(--g-ink) !important;
  font-variant-numeric: tabular-nums;
}

/* ── Tabs ──────────────────────────────────────────────────────────────── */
[data-baseweb="tab-list"] {
  gap: 4px;
  background: var(--g-mist);
  padding: 6px;
  border-radius: var(--g-radius-md);
  border: 1px solid var(--g-hairline);
  flex-wrap: wrap;
}
[data-baseweb="tab"] {
  border-radius: var(--g-radius-sm) !important;
  padding: 8px 14px !important;
  font-size: 0.84rem !important;
  font-weight: 600 !important;
  color: var(--g-slate) !important;
  border: none !important;
  transition: background .15s ease, color .15s ease;
}
[data-baseweb="tab"]:hover {
  color: var(--g-teal) !important;
  background: rgba(13, 148, 136, 0.06) !important;
}
[aria-selected="true"][data-baseweb="tab"] {
  background: var(--g-paper) !important;
  color: var(--g-teal) !important;
  box-shadow: inset 0 -2px 0 var(--g-teal-soft), var(--g-shadow-xs);
}
[data-baseweb="tab"]:focus-visible {
  outline: 2px solid var(--g-teal-soft);
  outline-offset: 2px;
}

/* ── Forms ─────────────────────────────────────────────────────────────── */
[data-testid="stForm"] {
  background: var(--g-paper);
  border: 1px solid var(--g-hairline);
  border-radius: var(--g-radius-md);
  padding: 18px 20px;
  box-shadow: var(--g-shadow-xs);
  position: relative;
}
[data-testid="stForm"]::before {
  content: "";
  position: absolute; inset: 0 0 auto 0; height: 3px;
  border-radius: var(--g-radius-md) var(--g-radius-md) 0 0;
  background: linear-gradient(90deg, var(--g-teal-soft), var(--g-indigo));
  opacity: .85;
}

/* ── Inputs ────────────────────────────────────────────────────────────── */
.stTextInput input,
.stTextArea textarea,
[data-baseweb="select"] > div {
  border-radius: var(--g-radius-sm) !important;
  border-color: var(--g-hairline-2) !important;
  background-color: var(--g-paper) !important;
  font-size: 0.9rem !important;
  color: var(--g-ink) !important;
  transition: border-color .15s ease, box-shadow .15s ease;
}
.stTextInput input:focus,
.stTextArea textarea:focus,
[data-baseweb="select"] > div:focus-within {
  border-color: var(--g-teal-soft) !important;
  box-shadow: 0 0 0 3px rgba(20, 184, 166, 0.18) !important;
}

/* ── Buttons ───────────────────────────────────────────────────────────── */
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
  background: linear-gradient(135deg, var(--g-teal) 0%, #0F766E 60%, var(--g-indigo) 120%) !important;
  border: none !important;
  border-radius: var(--g-radius-sm) !important;
  font-weight: 700 !important;
  letter-spacing: .01em;
  padding: 0.6rem 1.15rem !important;
  box-shadow: 0 10px 24px -16px rgba(13, 148, 136, 0.65);
  transition: transform .12s ease, box-shadow .12s ease, filter .12s ease;
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
  transform: translateY(-1px);
  filter: brightness(1.04);
  box-shadow: 0 14px 28px -16px rgba(13, 148, 136, 0.75);
}
.stButton > button:not([kind="primary"]),
.stFormSubmitButton > button:not([kind="primary"]) {
  background: var(--g-paper) !important;
  color: var(--g-ink) !important;
  border: 1px solid var(--g-hairline-2) !important;
  border-radius: var(--g-radius-sm) !important;
  font-weight: 600 !important;
  transition: background .15s ease, border-color .15s ease;
}
.stButton > button:not([kind="primary"]):hover,
.stFormSubmitButton > button:not([kind="primary"]):hover {
  background: var(--g-mist) !important;
  border-color: var(--g-teal-soft) !important;
}
.stButton > button:focus-visible,
.stFormSubmitButton > button:focus-visible {
  outline: 2px solid var(--g-teal-soft);
  outline-offset: 2px;
}

/* ── Expanders ─────────────────────────────────────────────────────────── */
[data-testid="stExpander"] {
  border: 1px solid var(--g-hairline) !important;
  border-radius: var(--g-radius-md) !important;
  background: var(--g-paper);
  overflow: hidden;
  transition: border-color .15s ease, box-shadow .15s ease;
  margin-bottom: 0.75rem;
}
[data-testid="stExpander"]:hover {
  border-color: rgba(13, 148, 136, 0.32) !important;
  box-shadow: 0 8px 20px -16px rgba(13, 148, 136, 0.45);
}
[data-testid="stExpander"] details > summary {
  font-weight: 700;
  color: var(--g-ink);
  padding: 0.75rem 1rem;
}
[data-testid="stExpander"] details > summary::before {
  background: linear-gradient(180deg, var(--g-teal-soft), var(--g-indigo)) !important;
}

/* ── Alerts ────────────────────────────────────────────────────────────── */
[data-testid="stAlert"] {
  border-radius: var(--g-radius-md);
  border: 1px solid var(--g-hairline);
  background: var(--g-paper);
  box-shadow: 0 1px 0 rgba(15, 23, 42, 0.02);
}
[data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
  font-weight: 600;
  letter-spacing: -0.003em;
}

/* ── Dataframes ────────────────────────────────────────────────────────── */
[data-testid="stDataFrame"] {
  border: 1px solid var(--g-hairline);
  border-radius: var(--g-radius-md);
  overflow: hidden;
}

/* ── Reference cards ───────────────────────────────────────────────────── */
.gags-ref-card {
  background: var(--g-paper);
  border: 1px solid var(--g-hairline);
  border-radius: var(--g-radius-md);
  padding: 1rem 1.15rem;
  margin-bottom: 0.75rem;
  box-shadow: var(--g-shadow-xs);
  position: relative;
  overflow: hidden;
}
.gags-ref-card::before {
  content: "";
  position: absolute; left: 0; top: 12px; bottom: 12px; width: 3px;
  border-radius: 0 3px 3px 0;
  background: linear-gradient(180deg, var(--g-teal-soft), var(--g-indigo));
  opacity: .85;
}
.gags-ref-head {
  display: flex; justify-content: space-between; align-items: center;
  gap: 0.5rem; margin-bottom: 0.5rem; padding-left: 8px;
}
.gags-ref-index {
  font-size: 0.7rem; font-weight: 800; letter-spacing: 0.1em;
  text-transform: uppercase; color: var(--g-teal);
}
.gags-ref-type {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 0.2rem 0.6rem; border-radius: 999px;
  font-size: 0.7rem; font-weight: 700; letter-spacing: 0.01em;
  border: 1px solid var(--g-hairline);
  background: var(--g-mist);
  color: var(--g-slate);
  white-space: nowrap;
}
.gags-ref-title {
  font-size: 0.95rem; font-weight: 700; color: var(--g-ink);
  margin-bottom: 0.3rem; line-height: 1.35; padding-left: 8px;
}
.gags-ref-meta {
  font-size: 0.82rem; color: var(--g-slate); padding-left: 8px;
}
.gags-ref-meta strong { color: var(--g-ink); }
.gags-ref-link {
  margin-top: 0.55rem; margin-left: 8px;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.74rem; color: var(--g-slate);
  background: var(--g-mist);
  border: 1px solid var(--g-hairline);
  padding: 0.45rem 0.7rem;
  border-radius: var(--g-radius-sm);
  overflow-wrap: anywhere;
  line-height: 1.5;
}
.gags-ref-note {
  margin-top: 0.55rem; margin-left: 8px;
  font-size: 0.78rem; color: var(--g-muted);
}
.gags-ref-note strong { color: var(--g-slate); }

/* ── Hash strip ────────────────────────────────────────────────────────── */
.gags-hash {
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 0.74rem;
  color: var(--g-slate);
  background: var(--g-mist);
  border: 1px solid var(--g-hairline);
  padding: 0.45rem 0.7rem;
  border-radius: var(--g-radius-sm);
  overflow-wrap: anywhere;
  line-height: 1.5;
}

/* ── Status pill (used inline) ─────────────────────────────────────────── */
.gags-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 0.22rem 0.62rem; border-radius: 999px;
  font-size: 0.72rem; font-weight: 700;
  border: 1px solid var(--g-hairline);
  background: var(--g-mist); color: var(--g-slate);
}
.gags-pill::before {
  content: ""; width: 6px; height: 6px; border-radius: 999px;
  background: currentColor;
}
.gags-pill--ok { background: rgba(5,150,105,.08); border-color: rgba(5,150,105,.30); color: var(--g-emerald); }
.gags-pill--warn { background: rgba(245,158,11,.08); border-color: rgba(245,158,11,.32); color: #B45309; }
.gags-pill--err { background: rgba(225,29,72,.08); border-color: rgba(225,29,72,.30); color: var(--g-rose); }

/* ── Responsive ────────────────────────────────────────────────────────── */
@media (max-width: 900px) {
  .block-container { padding-top: 1rem !important; }
}
</style>
"""


def render_expert_references(raw_text):
    """Render the applicant's reference entries as readable review cards."""
    blocks = [block.strip() for block in str(raw_text or "").split("\n\n") if block.strip()]
    if not blocks:
        st.caption("No references supplied.")
        return
    for index, block in enumerate(blocks, start=1):
        fields = {}
        for line in block.splitlines():
            key, separator, value = line.partition(":")
            if separator:
                fields[key.strip().lower()] = value.strip()
        if "type" not in fields or "title" not in fields:
            st.write(block)
            continue
        note_html = ""
        check = fields.get("centre check", "Not specified")
        if check and check != "Not specified":
            note_html = (
                f'<div class="gags-ref-note"><strong>Applicant\'s note:</strong> '
                f'{check}</div>'
            )
        st.markdown(
            f"""
            <div class="gags-ref-card">
              <div class="gags-ref-head">
                <span class="gags-ref-index">Reference {index}</span>
                <span class="gags-ref-type">{fields.get("type", "Not provided")}</span>
              </div>
              <div class="gags-ref-title">{fields.get("title", "Not provided")}</div>
              <div class="gags-ref-meta">
                <strong>Issuer / organisation:</strong> {fields.get("issuer", "Not provided")}
                &nbsp;·&nbsp; <strong>Year:</strong> {fields.get("year", "Not provided")}
              </div>
              <div class="gags-ref-link">
                <strong>Verification:</strong> {fields.get("verification", "Not provided")}
              </div>
              {note_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


st.set_page_config(page_title="GAGS | Admin & Expert Onboarding", page_icon="🛡️", layout="wide")
inject_workflow_style()
inject_gags_white_style()
if not st.session_state.get("_gags_admin_onboarding_css"):
    st.markdown(_ADMIN_CSS, unsafe_allow_html=True)
    st.session_state["_gags_admin_onboarding_css"] = True
render_hero("GAGS · Centre operations", "Expert onboarding and review assignments",
            "Verify expertise once, then assign reviewers to a whole venture or to one case and a defined assurance question.")

db = database_path()
ok, reason = inspect_database(db)
if not ok:
    st.error(reason)
    st.stop()
user = getattr(st, "user", None)
authenticated = bool(user is not None and getattr(user, "is_logged_in", False))
try:
    actor_sub = identity_key(user) if authenticated else ""
except ValueError:
    actor_sub = ""
actor_name = str(getattr(user, "name", "") or "").strip() if authenticated else ""
if not actor_sub or not actor_name:
    st.error("Open GAGS through Home.py; the central entry point handles sign-in and role routing.")
    st.stop()
try:
    configured_admins = {str(s).strip() for s in st.secrets.get("gags", {}).get("platform_admin_subjects", [])}
except Exception:
    configured_admins = set()
is_platform_admin = actor_sub in configured_admins
access.init_access(db)
submission_reports.init(db)
experts.init(db)

# Scope first, then show the relevant tasks. Expert credentialing stays platform-admin-only.
ventures = access.admin_projects(db, actor_sub)
venture_map = {p["id"]: p["name"] for p in ventures}

st.markdown("### The access workflow")
flow = st.columns(4)
flow_items = [
    ("01", "Verify expertise", "Platform admin checks an expert application."),
    ("02", "Choose review scope", "Select one venture or one GAGS case."),
    ("03", "Grant access", "Assign the narrowest role needed."),
    ("04", "Track and close", "Review progress, revoke access, and inspect the audit trail."),
]
for col, (number, title, detail) in zip(flow, flow_items):
    with col:
        with st.container(border=True):
            st.caption("STEP " + number)
            st.markdown("**" + title + "**")
            st.caption(detail)

st.markdown("### Choose the venture")
if ventures:
    pid = st.selectbox("Venture", list(venture_map), format_func=venture_map.get, key="gags_admin_project")
    selected_venture_name = venture_map[pid]
else:
    pid = None
    selected_venture_name = ""
    if not is_platform_admin:
        st.info("This account has no administrator role for an active venture.")
        st.stop()
    st.info("No active ventures are registered. You can still review expert applications; venture and case assignments will appear when a venture is available.")

pending = experts.list_applications(db, actor_sub, "pending") if is_platform_admin else []
if pid:
    with connect(db) as c:
        counts = c.execute("""SELECT COUNT(*) AS cases,
            SUM(CASE WHEN declared_ai=1 THEN 1 ELSE 0 END) AS ai_cases
            FROM gags_submissions WHERE project_id=?""", (pid,)).fetchone()
        identity_count = c.execute("SELECT COUNT(*) AS n FROM gags_user_directory").fetchone()["n"]
    roster = access.access_roster(db, pid, actor_sub)
    assignments = experts.case_assignments_for_venture(db, pid, actor_sub)
    approved_for_venture = experts.approved_experts(db, actor_sub, pid)
    metrics = st.columns(4)
    metrics[0].metric("Submissions", counts["cases"] or 0)
    metrics[1].metric("AI assurance cases", counts["ai_cases"] or 0)
    metrics[2].metric("Venture reviewers", sum(row["role"] == "reviewer" for row in roster))
    metrics[3].metric("Active case assignments", sum(row["status"] == "active" for row in assignments))
else:
    roster, assignments, approved_for_venture = [], [], []
    metrics = st.columns(2)
    metrics[0].metric("Pending expert applications", len(pending))
    with connect(db) as c:
        identity_count = c.execute("SELECT COUNT(*) AS n FROM gags_user_directory").fetchone()["n"]
    metrics[1].metric("Signed-in accounts", identity_count)

st.markdown("### Select a task")
if is_platform_admin:
    tab_titles = ["Expert verification", "Venture-wide access", "Case-specific assignment", "Review activity & audit"]
else:
    tab_titles = ["Venture-wide access", "Case-specific assignment", "Review activity & audit"]
tabs = st.tabs(tab_titles)

# 01 · Credential an expert; this never grants case access by itself.
if is_platform_admin:
    with tabs[0]:
        st.markdown("#### Verify an expert application")
        st.caption("Identity, qualifications and references are checked here. Approval adds the person to the eligible expert pool only; it does not grant access to a venture or case.")
        if pending:
            app_labels = {row["subject"]: f"{row['display_name']} · {row['primary_domain']} · applied {row['applied_at'][:10]}" for row in pending}
            selected_sub = st.selectbox("Pending application", list(app_labels), format_func=app_labels.get, key="gags_expert_pending")
            applicant = next(row for row in pending if row["subject"] == selected_sub)
            left, right = st.columns([1.2, 1])
            with left:
                with st.container(border=True):
                    st.markdown("**Applicant profile**")
                    st.write(f"**Name:** {applicant['display_name']}\n\n**Verified account email:** {applicant['email']}\n\n**Identity provider:** {applicant['issuer']}")
                    st.write(f"**Primary domain:** {applicant['primary_domain']}\n\n**Specific areas:** {', '.join(json.loads(applicant['specialties_json']))}\n\n**Relevant years:** {applicant['experience_years']}")
                    st.write("**Qualifications / credentials**\n\n" + applicant["qualifications"])
                    st.write("**Affiliation**\n\n" + applicant["affiliation"])
                    st.write("**Availability**\n\n" + applicant["availability"])
                    st.write("**Conflict-of-interest declaration**\n\n" + applicant["conflict_declaration"])
            with right:
                with st.container(border=True):
                    st.markdown("**Verification references**")
                    render_expert_references(applicant["evidence_refs"])
                with st.form("gags_expert_decision_" + selected_sub):
                    st.markdown("**Record credentialing outcome**")
                    decision = st.selectbox("Outcome", ("approved", "changes_requested", "declined", "suspended"),
                        format_func=lambda value: {"approved": "Approve for expert pool", "changes_requested": "Request more information", "declined": "Do not approve", "suspended": "Suspend expert status"}[value])
                    note = st.text_area("Verification record and rationale (10–2,000 characters)", max_chars=2000,
                        placeholder="Record what you checked, the sources used, any limitations, and why the outcome follows.")
                    save_decision = st.form_submit_button("Save credentialing decision", type="primary", use_container_width=True)
                if save_decision:
                    try:
                        experts.decide_application(db, subject=selected_sub, actor_sub=actor_sub,
                                                   actor_name=actor_name, decision=decision, note=note)
                        st.success("Credentialing decision saved to the audit trail.")
                        st.rerun()
                    except (ValueError, PermissionError, OSError) as exc:
                        st.error(str(exc))
        else:
            st.success("No expert applications are waiting for verification.")
        approved_all = []
        for project in access.admin_projects(db, actor_sub):
            try:
                approved_all = experts.approved_experts(db, actor_sub, project["id"])
                break
            except (ValueError, PermissionError):
                continue
        with st.expander("Approved expert pool", expanded=False):
            if approved_all:
                st.dataframe(pd.DataFrame(approved_all).assign(
                    Specialties=lambda frame: frame["specialties_json"].map(lambda value: ", ".join(json.loads(value)))
                ).drop(columns=["subject", "specialties_json", "status"]), hide_index=True, use_container_width=True)
            else:
                st.caption("No approved expert profiles yet.")
        with st.expander("Credentialing audit history", expanded=False):
            all_applications = []
            for status in experts.STATUSES:
                all_applications.extend(experts.list_applications(db, actor_sub, status))
            expert_names = {row["subject"]: row["display_name"] for row in all_applications}
            if expert_names:
                audit_subject = st.selectbox("Expert", list(expert_names), format_func=expert_names.get,
                                             key="gags_expert_audit_subject")
                audit_rows = experts.expert_audit(db, audit_subject, actor_sub)
                if audit_rows:
                    audit_frame = pd.DataFrame(audit_rows).rename(columns={"occurred_at": "Time", "actor_name": "Recorded by", "action": "Event", "integrity": "Integrity"})
                    st.dataframe(audit_frame, hide_index=True, use_container_width=True)
                else:
                    st.caption("No credentialing events recorded yet.")
            else:
                st.caption("No expert applications are available for audit review.")

# Role definitions stay adjacent to the access grant controls.
venture_tab = tabs[1] if is_platform_admin else tabs[0]
case_tab = tabs[2] if is_platform_admin else tabs[1]
activity_tab = tabs[3] if is_platform_admin else tabs[2]

with venture_tab:
    st.markdown("#### Venture Reviewer access")
    st.write("A **Venture Reviewer** has standing reviewer access to every GAGS case under the selected venture. Grant this only when that continuing, venture-wide scope is intended.")
    st.info("Use case-specific assignment for a one-off expert opinion. A case-specific expert sees only the assigned submission and cannot record the Centre’s overall decision.")
    if pid:
        eligible = [row for row in approved_for_venture if row["subject"] not in {entry["subject"] for entry in roster} and row["subject"] != actor_sub]
        left, right = st.columns([1, 1.2])
        with left:
            with st.container(border=True):
                st.markdown("**Grant venture-wide access**")
                if eligible:
                    choices = {row["subject"]: f"{row['display_name']} · {row['primary_domain']} · {', '.join(json.loads(row['specialties_json']))}" for row in eligible}
                    with st.form("gags_venture_reviewer_grant"):
                        target_sub = st.selectbox("Approved expert", list(choices), format_func=choices.get)
                        st.caption("Access is scoped to: " + selected_venture_name)
                        grant = st.form_submit_button("Grant Venture Reviewer access", type="primary", use_container_width=True)
                    if grant:
                        target = next(row for row in eligible if row["subject"] == target_sub)
                        try:
                            access.add_reviewer(db, pid, actor_sub, actor_name, target_sub, target["display_name"])
                            st.success("Venture Reviewer access granted and recorded.")
                            st.rerun()
                        except (ValueError, PermissionError) as exc:
                            st.error(str(exc))
                else:
                    st.info("No approved, unassigned experts are eligible. Verify an expert first or use the case-specific assignment tab.")
        with right:
            st.markdown("**Current venture access roster**")
            roster = access.access_roster(db, pid, actor_sub)
            if roster:
                frame = pd.DataFrame(roster).rename(columns={"display_name": "Name", "role": "Role", "granted_at": "Granted at", "subject": "OIDC identity key"})
                st.dataframe(frame, hide_index=True, use_container_width=True)
            else:
                st.caption("No venture-wide reviewer roles have been provisioned.")
            reviewer_options = {row["subject"]: row["display_name"] for row in roster if row["role"] == "reviewer"}
            if reviewer_options:
                with st.form("gags_remove_venture_reviewer"):
                    remove_sub = st.selectbox("Reviewer to remove", list(reviewer_options), format_func=reviewer_options.get)
                    remove = st.form_submit_button("Remove Venture Reviewer access")
                if remove:
                    try:
                        access.remove_reviewer(db, pid, actor_sub, actor_name, remove_sub)
                        st.success("Venture Reviewer access removed. Audit history is retained.")
                        st.rerun()
                    except (ValueError, PermissionError) as exc:
                        st.error(str(exc))
    else:
        st.info("Select an active venture to manage venture-wide reviewer access.")

with case_tab:
    st.markdown("#### Assign an expert to one GAGS case")
    st.write("A **case-specific expert** provides a scoped specialist assessment for one submission. They do not receive venture-wide access and do not record the Centre’s overall review decision.")
    if pid:
        with connect(db) as c:
            case_rows = [dict(row) for row in c.execute("SELECT case_id,title,declared_ai,innovation_domain,submitter_sub FROM gags_submissions WHERE project_id=? ORDER BY created_at DESC", (pid,))]
        approved_for_case = experts.approved_experts(db, actor_sub, pid)
        if approved_for_case and case_rows:
            expert_choices = {row["subject"]: f"{row['display_name']} · {row['primary_domain']}" for row in approved_for_case}
            case_choices = {row["case_id"]: f"{row['title']} · {row['case_id']}" for row in case_rows}
            with st.form("gags_case_expert_assignment"):
                a, b = st.columns(2)
                target_sub = a.selectbox("Approved expert", list(expert_choices), format_func=expert_choices.get)
                case_id = b.selectbox("GAGS case", list(case_choices), format_func=case_choices.get)
                domain = st.selectbox("Review domain", experts.DOMAINS)
                instruction = st.text_area("Specific review question and scope", max_chars=1200,
                    placeholder="State the precise claim, control, or evidence this expert should examine.")
                has_due = st.checkbox("Set a due date", value=False)
                due = st.date_input("Due date", value=date.today()) if has_due else None
                assign = st.form_submit_button("Create case-specific assignment", type="primary", use_container_width=True)
            if assign:
                try:
                    target_case = next(row for row in case_rows if row["case_id"] == case_id)
                    if target_sub == target_case["submitter_sub"]:
                        raise ValueError("The submitter cannot be appointed as an independent case reviewer.")
                    if not instruction.strip():
                        raise ValueError("Enter a specific question and scope before assigning the expert.")
                    experts.assign_case_expert(db, case_id=case_id, subject=target_sub, domain=domain,
                                               instruction=instruction, due_date=due.isoformat() if due else "",
                                               actor_sub=actor_sub, actor_name=actor_name)
                    st.success("Case-specific assignment created. The expert will see only this case in Step 04.")
                    st.rerun()
                except (ValueError, PermissionError, OSError) as exc:
                    st.error(str(exc))
        elif not case_rows:
            st.info("This venture has no GAGS submissions yet.")
        else:
            st.info("No approved experts are available for this venture. Complete expert verification first.")
    else:
        st.info("Select an active venture to assign an expert to a case.")

with activity_tab:
    st.markdown("#### Assignments, assessments and audit")
    st.caption("Use this view to follow assignment status and confirm which evidence snapshot a specialist assessment covers.")
    if pid:
        assignments = experts.case_assignments_for_venture(db, pid, actor_sub)
        with st.expander("Case-specific assignments", expanded=True):
            if assignments:
                frame = pd.DataFrame(assignments).rename(columns={"case_id": "GAGS case", "title": "Submission", "display_name": "Expert", "review_domain": "Review domain", "due_date": "Due", "status": "Assignment status", "assigned_at": "Assigned at", "assigned_by_name": "Assigned by", "expert_status": "Credential status"})
                st.dataframe(frame[["GAGS case", "Submission", "Expert", "Review domain", "Due", "Assignment status", "Credential status", "Assigned at", "Assigned by"]], hide_index=True, use_container_width=True)
                active_options = {row["assignment_id"]: f"{row['case_id']} · {row['display_name']} · {row['review_domain']}" for row in assignments if row["status"] == "active"}
                if active_options:
                    with st.form("gags_revoke_case_expert"):
                        assignment_id = st.selectbox("Active assignment to revoke", list(active_options), format_func=active_options.get)
                        revoke = st.form_submit_button("Revoke selected case assignment")
                    if revoke:
                        try:
                            experts.revoke_case_assignment(db, assignment_id, actor_sub, actor_name)
                            st.success("Case assignment revoked and audited.")
                            st.rerun()
                        except (ValueError, PermissionError) as exc:
                            st.error(str(exc))
            else:
                st.caption("No case-specific expert assignments have been made for this venture.")

        assessment_rows = experts.assessments_for_venture(db, pid, actor_sub)
        with st.expander("Specialist assessments received", expanded=False):
            if assessment_rows:
                assessment_labels = {row["assessment_id"]: f"{row['case_id']} · {row['display_name']} · {row['review_domain']} · {row['recommendation']} · {row['created_at'][:10]}" for row in assessment_rows}
                selected_assessment_id = st.selectbox("Assessment", list(assessment_labels), format_func=assessment_labels.get, key="gags_expert_assessment_view")
                selected_assessment = next(row for row in assessment_rows if row["assessment_id"] == selected_assessment_id)
                if selected_assessment["integrity"] != "verified":
                    st.error("This specialist assessment failed its integrity check. Do not rely on it until investigated.")
                else:
                    st.success("Integrity verified · " + selected_assessment["recommendation"].replace("_", " ").title())
                    current_snapshot = submission_reports.readiness(db, selected_assessment["case_id"])["snapshot_sha256"]
                    freshness = "Current evidence snapshot" if selected_assessment["snapshot_sha256"] == current_snapshot else "Earlier evidence snapshot; reassessment may be needed"
                    st.caption(f"Evidence linkage: {freshness} · SHA-256 {selected_assessment['snapshot_sha256']}")
                    st.write("**Conflict check**\n\n" + (selected_assessment.get("conflict_check") or "Not recorded"))
                    st.write("**Findings**\n\n" + selected_assessment["findings"])
                    st.write("**Evidence references**\n\n" + (selected_assessment["evidence_refs"] or "None recorded"))
                    st.write("**Limitations and uncertainty**\n\n" + selected_assessment["limitations"])
                    st.caption("Assessment ID: " + selected_assessment["assessment_id"] + " · SHA-256: " + selected_assessment["payload_sha256"])
            else:
                st.caption("No specialist assessments have been submitted for this venture.")
        with st.expander("Role and access audit trail", expanded=False):
            audit = access.role_audit(db, pid, actor_sub)
            if audit:
                frame = pd.DataFrame(audit).rename(columns={"occurred_at": "Time", "actor_name": "Administrator", "target_name": "Target identity", "action": "Action", "old_role": "Previous role", "new_role": "New role", "detail": "Note"})
                st.dataframe(frame, hide_index=True, use_container_width=True)
            else:
                st.caption("No role changes recorded yet.")
    else:
        st.info("Select an active venture to view assignment activity and access history.")

st.caption("Expert verification, venture-wide reviewer grants and case-specific assignments remain separate audited actions. Existing submitter and administrator access is unchanged.")