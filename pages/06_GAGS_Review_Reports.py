"""Step 04 of the GAGS case pathway: independent review and report release."""
from __future__ import annotations

import html
import io
import json
import re
import zipfile
from xml.sax.saxutils import escape as xml_escape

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
review_accessible = [
    project for project in accessible
    if ((principal(db, project["id"], actor_sub) or {}).get("role") in ("reviewer", "admin"))
    or project["id"] in assigned_project_ids
]
project_cases_map = {}
for project in accessible:
    try:
        project_cases_map[project["id"]] = submission_reports.list_cases(db, project["id"], actor_sub)
    except (ValueError, PermissionError):
        project_cases_map[project["id"]] = []

if st.session_state.get("gags_review_project") not in labels:
    st.session_state["gags_review_project"] = None
if st.session_state.get("gags_review_case"):
    try:
        current_case = submission_reports.get_case(db, st.session_state["gags_review_case"])
        if not current_case or current_case["project_id"] not in labels:
            st.session_state["gags_review_case"] = None
    except (ValueError, OSError):
        st.session_state["gags_review_case"] = None

if review_accessible:
    st.sidebar.markdown("### Assigned ventures")
    st.sidebar.caption("Select a venture to open its assigned GAGS cases.")
    for project in review_accessible:
        project_id = project["id"]
        project_cases = project_cases_map.get(project_id, [])
        is_selected = st.session_state.get("gags_review_project") == project_id
        if st.sidebar.button(
            project["name"],
            key="gags_sidebar_venture_" + project_id,
            type="primary" if is_selected else "secondary",
            use_container_width=True,
        ):
            st.session_state["gags_review_project"] = project_id
            st.session_state["gags_review_case"] = None
            st.rerun()
        st.sidebar.caption(f"{len(project_cases)} assigned case(s)" + (" · selected" if is_selected else ""))
        if is_selected:
            for sidebar_case in project_cases:
                label = sidebar_case["title"]
                if len(label) > 48:
                    label = label[:45] + "…"
                if st.sidebar.button(
                    "↳ " + label,
                    key="gags_sidebar_case_" + sidebar_case["case_id"],
                    type="primary" if st.session_state.get("gags_review_case") == sidebar_case["case_id"] else "secondary",
                    use_container_width=True,
                ):
                    st.session_state["gags_review_project"] = project_id
                    st.session_state["gags_review_case"] = sidebar_case["case_id"]
                    st.rerun()

if not st.session_state.get("gags_review_project"):
    st.markdown("### Your assigned ventures")
    st.caption("Open a venture to see its assigned GAGS submissions. Your review progress is saved per case and is visible to you when you return.")
    dashboard_projects = review_accessible or accessible
    cards = st.columns(min(3, max(1, len(dashboard_projects))))
    for index, project in enumerate(dashboard_projects):
        project_role = principal(db, project["id"], actor_sub)
        project_cases = project_cases_map.get(project["id"], [])
        with cards[index % len(cards)]:
            st.markdown("#### " + html.escape(project["name"]))
            st.caption((project_role["role"].title() if project_role else "Case-specific expert") + f" · {len(project_cases)} assigned case(s)")
            if project_cases:
                open_label = "Open assigned venture" if project_role else "Open assigned case"
                if st.button(open_label, key="open_review_project_" + project["id"], type="primary", use_container_width=True):
                    st.session_state["gags_review_project"] = project["id"]
                    st.session_state["gags_review_case"] = None
                    st.rerun()
            else:
                st.info("No GAGS submissions are available yet.")
    st.stop()

selected_project = st.session_state["gags_review_project"]
if selected_project not in labels:
    st.session_state["gags_review_project"] = None
    st.rerun()
role = principal(db, selected_project, actor_sub)
role_label = role["role"].title() if role else "Case-specific expert"
st.caption(f"Signed in as {html.escape(actor_name)} · project role: {role_label}")

try:
    cases = project_cases_map.get(selected_project) or submission_reports.list_cases(db, selected_project, actor_sub)
except (ValueError, PermissionError) as exc:
    st.error(str(exc))
    st.stop()

if not cases:
    st.info("There are no GAGS submissions for this assigned record yet.")
    st.page_link("pages/00_GAGS_Workspace.py", label="Register a new GAGS submission", icon="📝")
    st.stop()

if not st.session_state.get("gags_review_case"):
    if st.button("← Back to assigned ventures", key="review_back_to_ventures"):
        st.session_state["gags_review_project"] = None
        st.rerun()
    st.markdown("### " + html.escape(labels[selected_project]))
    st.caption("Choose a case to start or continue its review. Draft notes stay private to the reviewer who saved them.")
    for item in cases:
        assignment_rows = expert_governance.assignment_for_case(db, item["case_id"], actor_sub)
        item_role = role["role"] if role else "Case-specific expert"
        draft = None
        if role and role["role"] in ("reviewer", "admin") and actor_sub != item["submitter_sub"]:
            try:
                draft = submission_reports.get_review_draft(db, item["case_id"], actor_sub)
            except (ValueError, PermissionError):
                draft = None
        gate = submission_reports.readiness(db, item["case_id"])
        applicable_keys = [key for key, _ in submission_reports.REVIEW_PROGRESS_CHECKS if key != "ai" or gate["ai_required"]]
        completed = sum(bool((draft or {}).get("checks", {}).get(key)) for key in applicable_keys)
        total = len(applicable_keys)
        latest_item = submission_reports.latest_review(db, item["case_id"])
        with st.container(border=True):
            st.markdown("#### " + html.escape(item["title"]))
            st.caption(f"{item['case_id']} · {submission_reports.SUBMISSION_TYPE_LABELS.get(item['submission_type'], item['submission_type'])} · {item_role}")
            if role and role["role"] in ("reviewer", "admin"):
                st.progress(completed / total, text=f"Your review progress · {completed} of {total} checks · {round(100 * completed / total)}%")
                if draft and draft.get("updated_at"):
                    st.caption("Last saved: " + draft["updated_at"] + (" · evidence changed since save; refresh your review" if draft.get("stale") else ""))
            else:
                prior = expert_governance.latest_assessment(db, assignment_rows[0]["assignment_id"], actor_sub) if assignment_rows else None
                st.caption("Specialist assessment: " + ("Submitted · " + prior["created_at"] if prior else "Not submitted"))
            st.caption("Centre readiness: " + ("Ready for independent review" if gate["state"] == "ready_for_independent_review" else "Evidence work remains") + (" · Decision recorded" if latest_item else ""))
            button_text = "Continue review" if (draft and draft.get("updated_at")) or latest_item else "Start review"
            if st.button(button_text, key="open_review_case_" + item["case_id"], type="primary", use_container_width=True):
                st.session_state["gags_review_case"] = item["case_id"]
                st.rerun()
    st.stop()

case_id = st.session_state["gags_review_case"]
selected_case = next(row for row in cases if row["case_id"] == case_id)
if st.button("← Back to assigned cases", key="review_back_to_cases"):
    st.session_state["gags_review_case"] = None
    st.rerun()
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

# These exports contain the submitter-facing case context only. Review drafts,
# reviewer notes, access rosters and audit records are deliberately excluded.
submission_context = {
    "case_id": case_id,
    "venture": labels[selected_project],
    "title": selected_case.get("title", ""),
    "submission_type": pathway_label,
    "domain": selected_case.get("innovation_domain", ""),
    "category": selected_case.get("category", ""),
    "version": selected_case.get("version_label", ""),
    "problem_or_research_question": selected_case.get("problem", ""),
    "proposed_approach": selected_case.get("proposal", ""),
    "intended_benefit": selected_case.get("intended_benefit", ""),
    "registration_dossier": registration,
}

def _context_text(value):
    if value is None:
        return "Not provided"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (str, int, float)):
        return str(value) if str(value).strip() else "Not provided"
    return ""

def _context_docx(payload):
    """Create a small, dependency-free Word document with readable sections."""
    def paragraph(text, *, bold=False, size=None, after=120):
        props = f'<w:spacing w:after="{after}"/>'
        if bold or size:
            props += "<w:rPr>" + ("<w:b/>" if bold else "") + (f'<w:sz w:val="{size}"/>' if size else "") + "</w:rPr>"
        safe = xml_escape(str(text)).replace("\n", "</w:t></w:r><w:r><w:t xml:space=\"preserve\">")
        return f"<w:p><w:pPr>{props}</w:pPr><w:r><w:t xml:space=\"preserve\">{safe}</w:t></w:r></w:p>"

    body = [paragraph("GAGS Submission Context", bold=True, size=34, after=240),
            paragraph("Reviewer copy · submitter-declared information", size=20, after=240)]
    metadata = (("Case ID", payload["case_id"]), ("Venture", payload["venture"]),
                ("Submission", payload["title"]), ("Pathway", payload["submission_type"]),
                ("Domain", payload["domain"]), ("Category", payload["category"]),
                ("Version", payload["version"]))
    for label, value in metadata:
        body.append(paragraph(f"{label}: {_context_text(value)}"))
    for heading, key in (("Problem or research question", "problem_or_research_question"),
                         ("Proposed approach", "proposed_approach"),
                         ("Intended benefit", "intended_benefit")):
        body.append(paragraph(heading, bold=True, size=24, after=80))
        body.append(paragraph(_context_text(payload.get(key))))

    def append_dossier(value, label=None, depth=0):
        if isinstance(value, dict):
            if label:
                body.append(paragraph(label, bold=True, size=22 if depth < 2 else 20, after=60))
            if not value:
                body.append(paragraph("Not provided"))
            for child_key, child_value in value.items():
                append_dossier(child_value, str(child_key).replace("_", " ").strip().title(), depth + 1)
        elif isinstance(value, list):
            body.append(paragraph(label or "Items", bold=True, after=60))
            if not value:
                body.append(paragraph("Not provided"))
            for child in value:
                if isinstance(child, (dict, list)):
                    append_dossier(child, "Entry", depth + 1)
                else:
                    body.append(paragraph("• " + _context_text(child)))
        else:
            body.append(paragraph(f"{label or 'Answer'}: {_context_text(value)}"))

    body.append(paragraph("Structured registration dossier", bold=True, size=28, after=120))
    if payload["registration_dossier"]:
        for key, value in payload["registration_dossier"].items():
            append_dossier(value, str(key).replace("_", " ").strip().title())
    else:
        body.append(paragraph("No structured registration answers were recorded."))
    body.append(paragraph("This export contains submission context only. It excludes reviewer notes and Centre-only records.", size=18, after=0))

    document_xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:body>' + "".join(body) + '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
        '</w:body></w:document>')
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>')
        archive.writestr("_rels/.rels", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>')
        archive.writestr("word/document.xml", document_xml)
    return output.getvalue()

safe_case = re.sub(r"[^A-Za-z0-9_-]+", "_", case_id).strip("_") or "gags_case"
download_cols = st.columns(2)
with download_cols[0]:
    st.download_button("Download submission context · Word", data=_context_docx(submission_context),
        file_name=f"GAGS_Submission_Context_{safe_case}.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        use_container_width=True)
with download_cols[1]:
    st.download_button("Download submission context · JSON",
        data=json.dumps(submission_context, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name=f"GAGS_Submission_Context_{safe_case}.json", mime="application/json",
        use_container_width=True)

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
    draft = submission_reports.get_review_draft(db, case_id, actor_sub)
    if draft.get("stale"):
        st.warning("The evidence changed after your last saved progress. Review the updated evidence before marking checks complete.")
    elif draft.get("updated_at"):
        st.caption("Your review draft was last saved " + draft["updated_at"] + ". Save progress as often as needed; this does not record a Centre decision.")
    st.markdown('<div class="gags-section-title">Review progress</div>', unsafe_allow_html=True)
    st.caption("Work through the checklist over one or more sessions. Draft notes are visible only to you. The Centre administrator can see completion status and last-save time, but not draft notes.")
    with st.form("gags_review_progress_" + case_id):
        progress_values = {}
        checklist_columns = st.columns(2)
        applicable_keys = [key for key, _ in submission_reports.REVIEW_PROGRESS_CHECKS if key != "ai" or gate["ai_required"]]
        completed_before_save = sum(bool(draft.get("checks", {}).get(key)) for key in applicable_keys)
        st.progress(completed_before_save / len(applicable_keys), text=f"Saved checklist progress · {completed_before_save} of {len(applicable_keys)} checks")
        for index, (key, label) in enumerate(submission_reports.REVIEW_PROGRESS_CHECKS):
            enabled = key != "ai" or gate["ai_required"]
            progress_values[key] = checklist_columns[index % 2].checkbox(
                label if enabled else label + " (not applicable)",
                value=bool(draft.get("checks", {}).get(key, False)) if enabled else True,
                disabled=not enabled,
                key="gags_review_check_" + case_id + "_" + key,
            )
        draft_notes = st.text_area("Private working notes (reviewer only)", value=draft.get("private_notes", ""), max_chars=6000,
                                   help="These notes are not included in the submitter report or visible in the admin progress table.")
        recommendation_options = ("",) + submission_reports.DECISIONS
        saved_recommendation = draft.get("draft_decision", "")
        draft_decision = st.selectbox("Provisional recommendation (not an official decision)", ("",) + submission_reports.DECISIONS,
            index=recommendation_options.index(saved_recommendation) if saved_recommendation in recommendation_options else 0,
            format_func=lambda value: "Not decided" if not value else {"accepted_for_next_stage": "Accept for next controlled stage", "changes_requested": "Request changes or more evidence", "not_recommended": "Do not recommend in current form"}[value])
        save_progress = st.form_submit_button("Save review progress", type="secondary", use_container_width=True)
    if save_progress:
        try:
            submission_reports.save_review_draft(db, case_id, actor_sub=actor_sub, actor_name=actor_name,
                checks=progress_values, private_notes=draft_notes, draft_decision=draft_decision)
            st.session_state["gags_review_flash"] = "Review progress saved. You can return to this case later."
            st.rerun()
        except (ValueError, PermissionError, OSError) as exc:
            st.error(str(exc))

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
        public_reason = st.text_area("Reason shared with the submitter (10–3000 characters)")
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

st.caption("To return to the assurance workbench, select Step 03 · Scientific & AI Assurance from the GAGS sidebar.")
