"""GAGS Centre dashboard for expert verification and scoped assignments."""
from __future__ import annotations

from datetime import date
import json

import pandas as pd
import streamlit as st

from gags_assurance import submission_reports
from gags_platform.flow_ui import inject_workflow_style, render_hero
from gags_platform.identity import identity_key
from gags_platform.workspace import connect
from gags_vic.workflow import evidence_access as access
from gags_vic.workflow import expert_governance as experts
from gags_vic.workflow.venture_sync import database_path, inspect_database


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
        st.markdown(f"**Reference {index} · {fields['type']}**")
        st.write("**Record:** " + fields.get("title", "Not provided"))
        st.write("**Issuer / organisation:** " + fields.get("issuer", "Not provided") + " · **Year:** " + fields.get("year", "Not provided"))
        st.write("**Verification link or identifier:** " + fields.get("verification", "Not provided"))
        if fields.get("centre check", "Not specified") != "Not specified":
            st.caption("Applicant's note: " + fields["centre check"])


st.set_page_config(page_title="GAGS | Admin & Expert Onboarding", page_icon="🛡️", layout="wide")
inject_workflow_style()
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

if is_platform_admin:
    st.markdown("### Centre expert credentialing queue")
    st.caption("Platform administrators verify the person's identity, qualifications and references. An approval adds them to the eligible expert pool; it does not grant access to any case.")
    pending = experts.list_applications(db, actor_sub, "pending")
    if not pending:
        st.success("No expert applications are waiting for verification.")
    else:
        app_labels = {row["subject"]: f"{row['display_name']} · {row['primary_domain']} · applied {row['applied_at'][:10]}" for row in pending}
        selected_sub = st.selectbox("Pending expert application", list(app_labels), format_func=app_labels.get, key="gags_expert_pending")
        applicant = next(row for row in pending if row["subject"] == selected_sub)
        with st.expander("Review application details", expanded=True):
            st.write(f"**Name:** {applicant['display_name']}  \n**Verified account email:** {applicant['email']}  \n**Identity provider:** {applicant['issuer']}")
            st.write(f"**Primary domain:** {applicant['primary_domain']}  \n**Specific areas:** {', '.join(json.loads(applicant['specialties_json']))}  \n**Relevant years:** {applicant['experience_years']}")
            st.write("**Qualifications / credentials**\n\n" + applicant["qualifications"])
            st.markdown("**Verification references**")
            render_expert_references(applicant["evidence_refs"])
            st.write("**Affiliation**\n\n" + applicant["affiliation"])
            st.write("**Availability**\n\n" + applicant["availability"])
            st.write("**Conflict-of-interest declaration**\n\n" + applicant["conflict_declaration"])
        with st.form("gags_expert_decision_" + selected_sub):
            decision = st.selectbox("Credentialing outcome", ("approved", "changes_requested", "declined", "suspended"),
                format_func=lambda value: {"approved": "Approve for expert pool", "changes_requested": "Request more information", "declined": "Do not approve", "suspended": "Suspend expert status"}[value])
            note = st.text_area("Verification record and rationale (10–2,000 characters)", max_chars=2000)
            save_decision = st.form_submit_button("Record Centre credentialing decision", type="primary")
        if save_decision:
            try:
                experts.decide_application(db, subject=selected_sub, actor_sub=actor_sub,
                                           actor_name=actor_name, decision=decision, note=note)
                st.success("Credentialing decision saved.")
                st.rerun()
            except (ValueError, PermissionError, OSError) as exc:
                st.error(str(exc))
        with st.expander("Expert credentialing audit history", expanded=False):
            audit_rows = experts.expert_audit(db, selected_sub, actor_sub)
            if audit_rows:
                audit_frame = pd.DataFrame(audit_rows).rename(columns={"occurred_at": "Time", "actor_name": "Recorded by", "action": "Event", "integrity": "Integrity"})
                st.dataframe(audit_frame[["Time", "Recorded by", "Event", "details", "Integrity"]], hide_index=True, use_container_width=True)
            else:
                st.caption("No credentialing events recorded yet.")

    with st.expander("Approved expert pool", expanded=False):
        approved_all = []
        for project in access.admin_projects(db, actor_sub):
            try:
                approved_all = experts.approved_experts(db, actor_sub, project["id"])
                break
            except (ValueError, PermissionError):
                continue
        if approved_all:
            st.dataframe(pd.DataFrame(approved_all).assign(
                Specialties=lambda frame: frame["specialties_json"].map(lambda value: ", ".join(json.loads(value)))
            ).drop(columns=["subject", "specialties_json", "status"]), hide_index=True, use_container_width=True)
        else:
            st.caption("No approved expert profiles yet.")

ventures = access.admin_projects(db, actor_sub)
if not ventures:
    st.info("Platform administrator access is active. No active ventures are registered yet." if is_platform_admin else "This account has no administrator role for an active venture.")
    st.stop()

venture_map = {p["id"]: p["name"] for p in ventures}
pid = st.selectbox("Venture under administration", list(venture_map), format_func=venture_map.get, key="gags_admin_project")
with connect(db) as c:
    counts = c.execute("""SELECT COUNT(*) AS cases,
        SUM(CASE WHEN declared_ai=1 THEN 1 ELSE 0 END) AS ai_cases
        FROM gags_submissions WHERE project_id=?""", (pid,)).fetchone()
    identity_count = c.execute("SELECT COUNT(*) AS n FROM gags_user_directory").fetchone()["n"]
roster = access.access_roster(db, pid, actor_sub)
assignments = experts.case_assignments_for_venture(db, pid, actor_sub)
metrics = st.columns(4)
metrics[0].metric("GAGS submissions", counts["cases"] or 0)
metrics[1].metric("AI assurance cases", counts["ai_cases"] or 0)
metrics[2].metric("Venture-wide reviewers", sum(row["role"] == "reviewer" for row in roster))
metrics[3].metric("Signed-in accounts", identity_count)

st.markdown("### Reviewer progress")
st.caption("Progress is grouped by GAGS case and assigned Venture Reviewer. Draft notes remain private to the reviewer; this view shows checklist completion, save time and whether a Centre decision has been recorded.")
try:
    progress_rows = submission_reports.review_progress_for_project(db, pid, actor_sub)
except (ValueError, PermissionError, OSError) as exc:
    progress_rows = []
    st.error("Could not load reviewer progress: " + str(exc))
if progress_rows:
    progress_frame = pd.DataFrame(progress_rows).rename(columns={
        "case_id": "GAGS case", "submission": "Submission", "reviewer": "Reviewer",
        "progress": "Checklist progress", "status": "Review status", "last saved": "Last saved",
        "latest Centre decision": "Centre decision",
    })
    st.dataframe(progress_frame, hide_index=True, use_container_width=True)
elif counts["cases"]:
    st.info("No venture-wide reviewers have been assigned to these cases yet. Case-specific specialist assignments and their submitted assessments appear in the sections below.")
else:
    st.caption("Reviewer progress will appear after a GAGS submission is registered and a Venture Reviewer is assigned.")

st.markdown("### Provision a Venture Reviewer")
st.caption("A Venture Reviewer has access to all GAGS cases under this selected venture and can take part in the independent Centre review. Use this only when the expert needs standing venture-wide access.")
eligible = experts.approved_experts(db, actor_sub, pid)
already_granted = {row["subject"] for row in roster}
eligible = [row for row in eligible if row["subject"] not in already_granted and row["subject"] != actor_sub]
if eligible:
    choices = {row["subject"]: f"{row['display_name']} · {row['primary_domain']} · {', '.join(json.loads(row['specialties_json']))}" for row in eligible}
    with st.form("gags_venture_reviewer_grant"):
        target_sub = st.selectbox("Approved expert", list(choices), format_func=choices.get)
        grant = st.form_submit_button("Grant Venture Reviewer access", type="primary")
    if grant:
        target = next(row for row in eligible if row["subject"] == target_sub)
        try:
            access.add_reviewer(db, pid, actor_sub, actor_name, target_sub, target["display_name"])
            st.success("Venture Reviewer access granted and recorded in the role audit trail.")
            st.rerun()
        except (ValueError, PermissionError) as exc:
            st.error(str(exc))
else:
    st.info("No approved, unassigned experts are eligible for venture-wide access. For a single case, use the case-specific assignment below.")

st.markdown("### Assign a specialist to one GAGS case")
st.caption("A Case Reviewer sees only the assigned submission and records a domain-specific assessment. They do not make the Centre's overall decision.")
with connect(db) as c:
    case_rows = [dict(row) for row in c.execute("SELECT case_id,title,declared_ai,innovation_domain,submitter_sub FROM gags_submissions WHERE project_id=? ORDER BY created_at DESC", (pid,))]
approved_for_case = experts.approved_experts(db, actor_sub, pid)
if approved_for_case and case_rows:
    expert_choices = {row["subject"]: f"{row['display_name']} · {row['primary_domain']}" for row in approved_for_case}
    case_choices = {row["case_id"]: f"{row['case_id']} · {row['title']}" for row in case_rows}
    with st.form("gags_case_expert_assignment"):
        a, b = st.columns(2)
        target_sub = a.selectbox("Approved expert", list(expert_choices), format_func=expert_choices.get)
        case_id = b.selectbox("GAGS case", list(case_choices), format_func=case_choices.get)
        domain = st.selectbox("Review domain", experts.DOMAINS)
        instruction = st.text_area("Specific review question / scope", max_chars=1200,
                                   placeholder="For example: assess whether the submitted AI performance and validation claims are supported by the evidence in this case.")
        has_due = st.checkbox("Set a due date", value=False)
        due = st.date_input("Due date", value=date.today()) if has_due else None
        assign = st.form_submit_button("Assign specialist to this case", type="primary")
    if assign:
        try:
            target_case = next(row for row in case_rows if row["case_id"] == case_id)
            if target_sub == target_case["submitter_sub"]:
                raise ValueError("The submitter cannot be appointed as an independent case reviewer.")
            experts.assign_case_expert(db, case_id=case_id, subject=target_sub, domain=domain,
                                       instruction=instruction, due_date=due.isoformat() if due else "",
                                       actor_sub=actor_sub, actor_name=actor_name)
            st.success("Case-specific expert assignment created. The expert will see only this case in Step 04.")
            st.rerun()
        except (ValueError, PermissionError, OSError) as exc:
            st.error(str(exc))
elif not case_rows:
    st.info("There are no GAGS submissions under this venture yet.")

st.markdown("### Venture Reviewer roster")
roster = access.access_roster(db, pid, actor_sub)
if roster:
    st.dataframe(pd.DataFrame(roster).rename(columns={"display_name": "Name", "role": "Role", "granted_at": "Granted at", "subject": "OIDC identity key"}), hide_index=True, use_container_width=True)
    reviewer_options = {r["subject"]: r["display_name"] for r in roster if r["role"] == "reviewer"}
    if reviewer_options:
        with st.form("gags_remove_venture_reviewer"):
            remove_sub = st.selectbox("Remove Venture Reviewer access", list(reviewer_options), format_func=reviewer_options.get)
            remove = st.form_submit_button("Remove Venture Reviewer access")
        if remove:
            try:
                access.remove_reviewer(db, pid, actor_sub, actor_name, remove_sub)
                st.success("Venture Reviewer access removed. Prior audit entries remain available.")
                st.rerun()
            except (ValueError, PermissionError) as exc:
                st.error(str(exc))
else:
    st.caption("No venture-wide reviewer roles have been provisioned.")

st.markdown("### Case-specific expert assignments")
if assignments:
    assignment_view = []
    for row in assignments:
        assessment = experts.latest_assessment(db, row["assignment_id"], row["subject"])
        current_hash = submission_reports.readiness(db, row["case_id"])["snapshot_sha256"]
        if not assessment:
            assessment_status = "Not submitted"
        elif assessment["integrity"] != "verified":
            assessment_status = "Integrity check failed"
        elif assessment["snapshot_sha256"] != current_hash:
            assessment_status = "Submitted · evidence changed since assessment"
        else:
            assessment_status = "Submitted · current evidence"
        assignment_view.append({
            "GAGS case": row["case_id"], "Submission": row["title"], "Expert": row["display_name"],
            "Review domain": row["review_domain"], "Due": row["due_date"] or "Not set",
            "Assignment status": row["status"], "Assessment progress": assessment_status,
            "Credential status": row["expert_status"], "Assigned at": row["assigned_at"],
            "Assigned by": row["assigned_by_name"],
        })
    table = pd.DataFrame(assignment_view)
    st.dataframe(table, hide_index=True, use_container_width=True)
    active_options = {row["assignment_id"]: f"{row['case_id']} · {row['display_name']} · {row['review_domain']}" for row in assignments if row["status"] == "active"}
    if active_options:
        with st.form("gags_revoke_case_expert"):
            assignment_id = st.selectbox("Revoke active case assignment", list(active_options), format_func=active_options.get)
            revoke = st.form_submit_button("Revoke this assignment")
        if revoke:
            try:
                experts.revoke_case_assignment(db, assignment_id, actor_sub, actor_name)
                st.success("Case assignment revoked and audited.")
                st.rerun()
            except (ValueError, PermissionError) as exc:
                st.error(str(exc))
else:
    st.caption("No case-specific expert assignments have been made for this venture.")

st.markdown("### Specialist assessments received by the Centre")
assessment_rows = experts.assessments_for_venture(db, pid, actor_sub)
if assessment_rows:
    assessment_labels = {row["assessment_id"]: f"{row['case_id']} · {row['display_name']} · {row['review_domain']} · {row['recommendation']} · {row['created_at'][:10]}" for row in assessment_rows}
    selected_assessment_id = st.selectbox("Assessment", list(assessment_labels), format_func=assessment_labels.get, key="gags_expert_assessment_view")
    selected_assessment = next(row for row in assessment_rows if row["assessment_id"] == selected_assessment_id)
    if selected_assessment["integrity"] != "verified":
        st.error("This specialist assessment failed its integrity check. Do not rely on it until investigated.")
    else:
        st.info("Integrity verified · case-specific recommendation: " + selected_assessment["recommendation"].replace("_", " ").title())
        current_snapshot = submission_reports.readiness(db, selected_assessment["case_id"])["snapshot_sha256"]
        freshness = "Current evidence snapshot" if selected_assessment["snapshot_sha256"] == current_snapshot else "Earlier evidence snapshot; obtain reassessment if the changed evidence is material"
        st.caption(f"Evidence linkage: {freshness} · SHA-256 {selected_assessment['snapshot_sha256']}")
        st.write("**Case-specific conflict check**\n\n" + (selected_assessment.get("conflict_check") or "Not recorded"))
        st.write("**Findings**\n\n" + selected_assessment["findings"])
        st.write("**Evidence references**\n\n" + (selected_assessment["evidence_refs"] or "None recorded"))
        st.write("**Limitations and uncertainty**\n\n" + selected_assessment["limitations"])
        st.caption("Assessment ID: " + selected_assessment["assessment_id"] + " · SHA-256: " + selected_assessment["payload_sha256"])
else:
    st.caption("No specialist assessments have been submitted for this venture.")

with st.expander("Access audit trail", expanded=False):
    audit = access.role_audit(db, pid, actor_sub)
    if audit:
        st.dataframe(pd.DataFrame(audit).rename(columns={"occurred_at": "Time", "actor_name": "Administrator", "target_name": "Target identity", "action": "Action", "old_role": "Previous role", "new_role": "New role", "detail": "Note"}), hide_index=True, use_container_width=True)
    else:
        st.caption("No role changes recorded yet.")

st.caption("Expert profile approval, Venture Reviewer grants, and case-specific specialist assignments are separate audited decisions. Submitter and administrator access are protected.")
