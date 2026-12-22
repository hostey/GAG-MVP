"""GAGS 3.0 project workspace: visible venture creation + saved VIC assessments.

Drop-in replacement for pages/00_GAGS_Workspace.py. Requires the existing
Sprint 1–2 gags_platform.workspace and Sprint 3 VIC workflow service.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import streamlit as st
from gags_platform.workspace import (
    create_project, get_project, init_db, latest_reports, list_events,
    list_projects, list_reports, set_project_status,
)

st.set_page_config(page_title="GAGS | Project Workspace", page_icon="📁", layout="wide")

st.markdown("""
<style>
.stApp { background-color: #FFFFFF; color: #172A42; }
[data-testid="stSidebar"] { background-color: #F7FAFF; }
.block-container { max-width: 1450px; padding-top: 1.8rem; }
[data-testid="stMetric"] { background: #F7FAFF; border: 1px solid #E1E8F1;
  border-radius: 14px; padding: 12px 16px; }
.gags-header { padding: 24px 28px; border: 1px solid #E1E8F1;
  background: linear-gradient(110deg,#F4F8FF,#FFFFFF); border-radius: 18px;
  margin-bottom: 20px; }
.gags-kicker { color: #245CAA; font-size: .76rem; font-weight: 750;
  letter-spacing: .11em; }
.gags-header h1 { margin: 6px 0; color: #172A42; font-size: 2rem; }
.gags-header p { color: #62748A; margin: 0; }
</style>
""", unsafe_allow_html=True)

st.markdown('''<div class="gags-header">
<div class="gags-kicker">GAGS 3.0 / PROJECT WORKSPACE</div>
<h1>Research & Venture Intelligence</h1>
<p>Create ventures, connect evidence, and review saved assessments in one workspace.</p>
</div>''', unsafe_allow_html=True)

DB = Path(os.environ.get(
    "GAGS_WORKSPACE_DB",
    str(Path(__file__).resolve().parents[1] / "data" / "gags_workspace.sqlite3"),
))

try:
    init_db(DB)
    projects = list_projects(DB)
except (OSError, sqlite3.Error) as exc:
    st.error("The workspace database could not be opened. Venture creation is unavailable.")
    st.code(f"Database: {DB}\nError: {exc}")
    st.info("Check that the project folder is writable and that GAGS_WORKSPACE_DB points to a writable location.")
    st.stop()

flash = st.session_state.pop("gags_workspace_flash", None)
if flash:
    st.success(flash)

# Creation is intentionally visible on the initial screen, not hidden in a tab.
left, right = st.columns([1.35, 1], gap="large")
with left:
    st.subheader("Create a Venture")
    st.caption("Start here. The venture will be saved immediately in the workspace database.")
    with st.form("gags_create_venture", clear_on_submit=True):
        venture_name = st.text_input(
            "Venture / product name *",
            placeholder="e.g. BusayoTrack Precision Agriculture",
        )
        venture_description = st.text_area(
            "Product description",
            placeholder="Describe the customer, problem and proposed solution.",
            height=100,
        )
        create_venture = st.form_submit_button(
            "Create Venture", type="primary", use_container_width=True,
        )
    if create_venture:
        try:
            project_id = create_project(DB, venture_name, "venture", venture_description)
            st.session_state["gags_selected_project"] = project_id
            st.session_state["gags_workspace_flash"] = (
                f"Venture '{venture_name.strip()}' created successfully. "
                "Select it below to view its workflow."
            )
            st.rerun()
        except ValueError as exc:
            st.error(f"Cannot create venture: {exc}")
        except (OSError, sqlite3.Error) as exc:
            st.error(f"Database write failed: {exc}")

with right:
    st.subheader("Workspace Overview")
    a, b = st.columns(2)
    a.metric("Active ventures", sum(p["project_type"] == "venture" for p in projects))
    b.metric("AI investigations", sum(p["project_type"] == "ai_investigation" for p in projects))
    st.metric("Saved report versions", sum(len(list_reports(DB, p["id"])) for p in projects))
    st.info("After creating a venture, open the Financial Viability page and select it from the active venture menu.")

with st.expander("Create a scientific AI investigation instead"):
    with st.form("gags_create_investigation", clear_on_submit=True):
        investigation_name = st.text_input("Investigation name *")
        investigation_description = st.text_area("Investigation description")
        create_investigation = st.form_submit_button("Create AI Investigation")
    if create_investigation:
        try:
            project_id = create_project(DB, investigation_name, "ai_investigation", investigation_description)
            st.session_state["gags_selected_project"] = project_id
            st.session_state["gags_workspace_flash"] = "AI investigation created successfully."
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
        except (OSError, sqlite3.Error) as exc:
            st.error(f"Database write failed: {exc}")

st.divider()
st.subheader("Existing Projects")
if not projects:
    st.info("No projects exist yet. Complete the Create a Venture form above to begin.")
    st.stop()

options = {p["id"]: p for p in projects}
selected = st.session_state.get("gags_selected_project")
if selected not in options:
    selected = projects[0]["id"]
project_id = st.selectbox(
    "Select a project",
    list(options),
    index=list(options).index(selected),
    format_func=lambda pid: f"{options[pid]['name']}  ·  {options[pid]['project_type'].replace('_',' ').title()}",
    key="gags_workspace_project_selector",
)
st.session_state["gags_selected_project"] = project_id
project = get_project(DB, project_id)

with st.container(border=True):
    st.markdown(f"### {project['name']}")
    st.caption(project["description"] or "No description provided")
    st.caption(f"Project ID: {project_id} · Created: {project['created_at']}")

if project["project_type"] == "venture":
    st.markdown("#### Venture assessment workflow")
    report_types = ("financial", "market", "assumption", "competition", "integrated")
    saved = latest_reports(DB, project_id)
    columns = st.columns(5)
    for column, report_type in zip(columns, report_types):
        column.metric(report_type.title(), "Saved" if report_type in saved else "Pending")
    st.caption("Saved indicates report presence, not independent verification or investment readiness.")

    st.markdown("#### Assessment actions")
    st.write("Generate reports in the VIC pages. Sprint 3 pages can save directly to this venture.")
    with st.expander("Import a legacy VIC JSON report (optional)"):
        with st.form("gags_legacy_report_import"):
            report_type = st.selectbox("Report category", ("financial", "market", "assumption", "competition"))
            uploaded = st.file_uploader("Report JSON", type=["json"])
            import_report = st.form_submit_button("Validate and Save Report")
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
                st.session_state["gags_workspace_flash"] = "Report validated and saved as a new version."
                st.rerun()
            except (ValueError, TypeError, KeyError, UnicodeError, json.JSONDecodeError) as exc:
                st.error(f"Import rejected: {exc}")
            except ImportError:
                st.error("Sprint 3 workflow service is missing. Install the Sprint 3 add-on before importing.")

    if all(t in saved for t in ("financial", "market", "assumption", "competition")):
        if st.button("Run Integrated Commercial Screening", type="primary"):
            try:
                from gags_vic.workflow.report_service import integrate_saved
                _, result = integrate_saved(DB, project_id)
                st.session_state["gags_workspace_flash"] = "Integrated screening completed and saved."
                st.rerun()
            except (ValueError, TypeError, KeyError) as exc:
                st.error(f"Screening rejected: {exc}")
    else:
        st.info("Complete and save all four source assessments to enable integrated screening.")
else:
    st.info("Scientific investigation created. The VIC workflow is available only for venture projects.")

st.markdown("#### Saved report versions")
reports = list_reports(DB, project_id)
if reports:
    st.dataframe(
        [{"Report": r["report_type"].title(), "Saved (UTC)": r["created_at"],
          "SHA-256": r["sha256"][:16] + "…", "Version ID": r["id"]} for r in reports],
        use_container_width=True, hide_index=True,
    )
    for report_type, data in latest_reports(DB, project_id).items():
        st.download_button(
            f"Export latest {report_type.title()} JSON",
            data=json.dumps(data, ensure_ascii=False, indent=2),
            file_name=f"gags_{report_type}_report.json", mime="application/json",
            key=f"gags_export_{project_id}_{report_type}",
        )
else:
    st.caption("No reports saved for this project yet.")

with st.expander("Project activity history"):
    events = list_events(DB, project_id)
    if not events:
        st.caption("No activity recorded.")
    for event in events:
        st.write(f"{event['created_at']} — {event['event_type']} — {event['detail']}")

with st.expander("Project administration"):
    st.warning("Archiving removes the project from the active-project selector but preserves its records.")
    if st.button("Archive selected project"):
        try:
            set_project_status(DB, project_id, "archived")
            st.session_state.pop("gags_selected_project", None)
            st.session_state["gags_workspace_flash"] = "Project archived."
            st.rerun()
        except (ValueError, sqlite3.Error) as exc:
            st.error(str(exc))
