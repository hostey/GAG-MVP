"""Step 04 of the GAGS case pathway: independent review and report release."""
from __future__ import annotations

import html
import json

import streamlit as st

from gags_assurance import submission_reports
from gags_platform.flow_ui import inject_gags_white_style, inject_workflow_style, render_flow, render_hero
from gags_platform.workspace import list_projects
from gags_platform.registration_display import render_registration_answers
from gags_vic.workflow.evidence_access import principal
from gags_vic.workflow import expert_governance
from gags_vic.workflow.venture_sync import database_path, inspect_database


st.set_page_config(page_title="GAGS | Review & Reports", page_icon="📑", layout="wide")
inject_workflow_style()
inject_gags_white_style()
render_hero(
    "Step 04 · GAGS assurance pathway",
    "Independent review and reports",
    "Review the evidence against the case record, document a reasoned decision and release the right report to each audience. A different authorised reviewer must release the reports.",
)
render_flow(4)

db = database_path()
ok, reason = inspect_database(db)
if not ok:
    st.error(reason)
    st.stop()

user = getattr(st, "user", None)
authenticated = bool(user is not None and getattr(user, "is_logged_in", False))
actor_sub = str(getattr(user, "sub", "") or "").strip() if authenticated else ""
actor_name = str(getattr(user, "name", "") or "") if authenticated else ""

if not actor_sub or not actor_name:
    st.error("Open GAGS through Home.py; the central entry point handles sign-in and role routing.")
    st.stop()
st.caption("GAGS sign-in is active for " + actor_name + ".")

projects = list_projects(db)
expert_governance.init(db)
my_expert_assignments = expert_governance.my_assignments(db, actor_sub)
assigned_project_ids = {row["project_id"] for row in my_expert_assignments}
accessible = [p for p in projects if principal(db, p["id"], actor_sub) or p["id"] in assigned_project_ids]
if not accessible:
    st.info("No GAGS case is assigned to your identity yet. Submit an item through Step 01, or ask a Centre administrator to provision your reviewer role for the relevant venture.")
    st.page_link("pages/00_GAGS_Workspace.py", label="Go to Step 01 · Submit & Register", icon="📝")
    st.stop()

labels = {p["id"]: p["name"] for p in accessible}
selected_project = st.selectbox(
    "Assigned GAGS case or venture",
    list(labels),
    format_func=lambda project_id: labels[project_id],
    key="gags_review_project",
)
role = principal(db, selected_project, actor_sub)
role_label = role["role"].title() if role else "Case-specific expert"
st.caption(f"Signed in as {html.escape(actor_name)} · project role: {role_label}")

try:
    cases = submission_reports.list_cases(db, selected_project, actor_sub)
except (ValueError, PermissionError) as exc:
    st.error(str(exc))
    st.stop()

if not cases:
    st.info("There are no GAGS submissions for this assigned record yet.")
    st.page_link("pages/00_GAGS_Workspace.py", label="Register a new GAGS submission", icon="📝")
    st.stop()

case_ids = [item["case_id"] for item in cases]
case_id = st.selectbox(
    "Submission",
    case_ids,
    format_func=lambda value: next(
        f"{row['case_id']} · {row['title']} · {row['status'].replace('_', ' ').title()}"
        for row in cases if row["case_id"] == value
    ),
    key="gags_review_case",
)
selected_case = next(row for row in cases if row["case_id"] == case_id)
case_assignments = expert_governance.assignment_for_case(db, case_id, actor_sub)
case_reviewer_only = not (role and role["role"] in ("reviewer", "admin")) and bool(case_assignments)

st.markdown("### " + html.escape(selected_case["title"]))
pathway_label = submission_reports.SUBMISSION_TYPE_LABELS.get(selected_case["submission_type"], selected_case["submission_type"].replace("_", " ").title())
registration = {}
try:
    registration = json.loads(selected_case.get("intake_profile_json") or "{}")
except (TypeError, ValueError):
    st.error("GAGS could not read the registration dossier. Stop review and contact the system administrator.")
st.caption(f"{pathway_label} · {selected_case.get('innovation_domain', 'domain not recorded')} · {selected_case.get('category', 'sector not recorded')} · version {selected_case['version_label']} · case {case_id}")
with st.expander("Submission context", expanded=False):
    st.markdown("**Structured registration dossier — submitter-declared, not independently verified**")
    if registration:
        render_registration_answers(st, registration)
    st.markdown("**Problem or research question**")
    st.write(selected_case["problem"])
    st.markdown("**Proposed approach**")
    st.write(selected_case["proposal"])
    st.markdown("**Intended benefit**")
    st.write(selected_case["intended_benefit"])

gate = submission_reports.readiness(db, case_id)
if gate["issues"]:
    st.warning("The case is not ready to be accepted for the next controlled stage.")
    for issue in gate["issues"]:
        st.write("• " + issue)
else:
    st.success("Required GAGS evidence is ready for independent review.")
st.caption("AI assurance required for this case: " + ("Yes" if gate["ai_required"] else "No"))

if case_reviewer_only:
    st.markdown("### Your specialist review assignment")
    st.caption("This assignment provides access to this case for specialist assessment only. It does not grant access to other submissions or authority to record the Centre's overall decision.")
    for assignment in case_assignments:
        st.markdown(f"**Review domain:** {html.escape(assignment['review_domain'])}")
        st.write("**Question from the Centre:** " + assignment["instruction"])
        st.write("**Due date:** " + (assignment["due_date"] or "Not set"))
        prior_assessment = expert_governance.latest_assessment(db, assignment["assignment_id"], actor_sub)
        if prior_assessment and prior_assessment["integrity"] != "verified":
            st.error("The saved specialist assessment failed integrity verification. Contact the Centre administrator.")
            continue
        if prior_assessment:
            st.info("Latest specialist assessment recorded: " + prior_assessment["created_at"])
            freshness = "current evidence snapshot" if prior_assessment["snapshot_sha256"] == gate["snapshot_sha256"] else "earlier evidence snapshot; reassessment may be needed"
            st.caption(f"Evidence linkage: {freshness} · SHA-256 {prior_assessment['snapshot_sha256']}")
        with st.form("gags_specialist_assessment_" + assignment["assignment_id"]):
            findings = st.text_area("Technical findings and reasoning", max_chars=6000)
            evidence_refs = st.text_area("Evidence inspected (stable record, report or repository references)", max_chars=3000)
            limitations = st.text_area("Limitations, uncertainty and any conflict management", max_chars=3000)
            conflict_check = st.selectbox("Case-specific conflict check", ("none identified", "potential conflict disclosed", "conflict; recusal requested"),
                format_func=lambda value: {"none identified": "No conflict identified", "potential conflict disclosed": "Potential conflict; disclose for Centre decision", "conflict; recusal requested": "Conflict exists; request recusal"}[value])
            conflict_details = st.text_area("Conflict details (required for a potential conflict)", max_chars=2000)
            recommendation = st.selectbox("Specialist recommendation", expert_governance.RECOMMENDATIONS,
                format_func=lambda value: {"supports": "Supports the claim / control", "supports_with_conditions": "Supports with stated conditions", "concerns": "Material concerns remain", "unable_to_assess": "Unable to assess with evidence supplied"}[value])
            save_specialist = st.form_submit_button("Submit specialist assessment to the Centre", type="primary")
        if save_specialist:
            try:
                assessment_id = expert_governance.record_specialist_assessment(
                    db, assignment_id=assignment["assignment_id"], subject=actor_sub,
                    reviewer_name=actor_name, findings=findings, evidence_refs=evidence_refs,
                    limitations=limitations, recommendation=recommendation,
                    conflict_check=conflict_check, conflict_details=conflict_details)
                st.success("Specialist assessment recorded for the Centre: " + assessment_id[:8])
                st.rerun()
            except (ValueError, PermissionError, OSError) as exc:
                st.error(str(exc))

try:
    _, snapshot = submission_reports.snapshot(db, case_id)
    humanitas_controls = snapshot["assurance"]["payload"].get("controls", {}) if snapshot["assurance"] and snapshot["assurance"].get("integrity") == "verified" else {}
except (ValueError, OSError) as exc:
    humanitas_controls = {}
    st.error("GAGS could not verify the current assurance record for the Humanitas crosswalk: " + str(exc))

with st.expander("Humanitas principles and GAGS control crosswalk", expanded=True):
    st.caption("GAGS applies the seven Humanitas AI Compact principles as a case-level assessment lens. This crosswalk points reviewers to existing GAGS controls; it is not a certificate of institutional compliance.")
    humanitas_answers = registration.get("humanitas", {})
    for principle in submission_reports.HUMANITAS_PRINCIPLES:
        st.markdown("**" + principle["label"] + "**")
        st.write(humanitas_answers.get(principle["key"], "No submitter reflection recorded."))
        status_items = []
        for control_id in principle["controls"]:
            control = humanitas_controls.get(control_id, {})
            label = control.get("title", "")
            status = control.get("status", "not yet assessed")
            status_items.append(f"{control_id} {label}: {status}".strip())
        st.caption("GAGS controls to examine: " + "; ".join(status_items))

latest = submission_reports.latest_review(db, case_id)
history = submission_reports.review_history(db, case_id)
review_applies = bool(latest and latest.get("snapshot_sha256") == gate["snapshot_sha256"])
if latest:
    st.info("Latest decision: " + latest["decision"].replace("_", " ").title() + " · " + latest["created_at"])
    if latest["integrity"] != "verified":
        st.error("The review audit chain failed integrity verification. GAGS blocks further review and report release.")
    elif latest["snapshot_sha256"] != gate["snapshot_sha256"]:
        st.warning("Evidence changed after this review. The decision no longer applies to the current snapshot; record a fresh review.")
if history:
    with st.expander("Review audit trail", expanded=False):
        for item in history:
            st.write(f"{item['created_at']} · {item['reviewer_name']} · {item['decision'].replace('_', ' ').title()} · integrity: {item['integrity']}")
            st.caption("Snapshot SHA-256: " + item["snapshot_sha256"])

history_intact = not history or history[0]["integrity"] == "verified"
can_review = bool(role and role["role"] in ("reviewer", "admin")) and actor_sub != selected_case["submitter_sub"] and history_intact
if role and role["role"] in ("reviewer", "admin") and actor_sub == selected_case["submitter_sub"]:
    st.warning("Separation of duties: the submitter cannot review their own case.")
if role and role["role"] in ("reviewer", "admin") and not history_intact:
    st.error("Review entry is disabled because the audit chain failed integrity verification.")

if can_review:
    st.markdown('<div class="gags-section-title">Record the independent decision</div>', unsafe_allow_html=True)
    with st.form("gags_independent_review_" + case_id):
        decision = st.selectbox(
            "Centre decision",
            submission_reports.DECISIONS,
            format_func=lambda value: {
                "accepted_for_next_stage": "Accept for next controlled stage",
                "changes_requested": "Request changes or more evidence",
                "not_recommended": "Do not recommend in current form",
            }[value],
        )
        public_reason = st.text_area("Reason shared with the submitter (10–3000 characters)", max_chars=3000)
        internal_notes = st.text_area("Internal Centre notes (not shared with the submitter)", max_chars=6000)
        save_decision = st.form_submit_button("Record review decision", type="primary", use_container_width=True)
    if save_decision:
        try:
            review_id = submission_reports.record_review(
                db, case_id, actor_sub=actor_sub, actor_name=actor_name,
                decision=decision, public_reason=public_reason, internal_notes=internal_notes,
            )
            st.session_state["gags_review_flash"] = "Independent review recorded: " + review_id[:8]
            st.rerun()
        except (ValueError, PermissionError, OSError) as exc:
            st.error(str(exc))

flash = st.session_state.pop("gags_review_flash", None)
if flash:
    st.success(flash)

if latest and latest.get("integrity") == "verified":
    if actor_sub == selected_case["submitter_sub"]:
        st.caption("The submitter receives only the shareable brief after it has been released.")
    elif actor_sub == latest["reviewer_sub"]:
        st.caption("A second authorised reviewer must release the two reports.")
    elif role and role["role"] in ("reviewer", "admin") and review_applies:
        if st.button("Release Centre dossier and submitter brief", type="primary", use_container_width=True, key="gags_release_" + case_id):
            try:
                submission_reports.publish_reports(db, case_id, actor_sub=actor_sub)
                st.session_state["gags_review_flash"] = "Both reports were released and integrity-hashed."
                st.rerun()
            except (ValueError, PermissionError, OSError) as exc:
                st.error(str(exc))

try:
    reports = submission_reports.list_reports(db, case_id, actor_sub=actor_sub) if role or actor_sub == selected_case["submitter_sub"] else []
    if reports:
        st.markdown('<div class="gags-section-title">Released GAGS reports</div>', unsafe_allow_html=True)
        for report in reports:
            if report["integrity"] != "verified":
                st.error("Report " + report["report_id"] + " failed its integrity check. Download is disabled.")
                continue
            label = "Centre scientific assurance dossier" if report["audience"] == "centre" else "Your shareable innovation assessment brief"
            st.download_button(label, report["markdown"], file_name=report["report_id"] + ".md", mime="text/markdown", key="download_" + report["report_id"], use_container_width=True)
            status = "current evidence snapshot" if report["source_snapshot_sha256"] == gate["snapshot_sha256"] else "earlier evidence snapshot"
            st.caption(report["report_id"] + " · " + status + " · SHA-256 " + report["content_sha256"])
except (ValueError, PermissionError) as exc:
    st.error(str(exc))

st.page_link("pages/04_GAGS_Scientific_Intelligence_Studio.py", label="Return to Step 03 · Scientific & AI Assurance")
