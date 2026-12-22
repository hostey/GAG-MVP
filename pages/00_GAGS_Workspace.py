"""Step 01 of the GAGS case pathway: authenticated innovation intake."""
from __future__ import annotations

import sqlite3
import json

import streamlit as st

from gags_assurance import submission_reports
from gags_orchestrator.gateway import KINDS
from gags_platform.flow_ui import inject_gags_white_style, inject_workflow_style, render_flow, render_hero
from gags_platform.registration_display import render_registration_answers
from gags_vic.workflow.venture_sync import database_path


st.set_page_config(page_title="GAGS | Submit & Register", page_icon="📝", layout="wide")
inject_workflow_style()
inject_gags_white_style()
render_hero(
    "Step 01 · GAGS assurance pathway",
    "Submit an idea, venture, innovation or research",
    "Register it once. GAGS creates the case and first version, then the Centre team builds the scientific and governance evidence, completes AI assurance when relevant, and issues a reviewed report for the Centre and a separate brief for you.",
)
render_flow(1)

st.markdown('<div class="gags-note"><strong>What happens after you submit:</strong> the case is registered against your verified sign-in identity. GAGS staff carry out the assessment. You can follow the case and download your shareable brief after an authorised reviewer releases it.</div>', unsafe_allow_html=True)
st.markdown("### Interested in serving as a GAGS expert reviewer?")
st.write("University staff, researchers and qualified practitioners can apply to join the Centre's expert pool. Read the eligibility guidance, see what evidence to prepare, and submit a profile for verification.")
st.page_link("pages/08_GAGS_Expert_Onboarding.py", label="Open the expert onboarding guide and application", icon="🧭")

user = getattr(st, "user", None)
authenticated = bool(user is not None and getattr(user, "is_logged_in", False))
if not authenticated:
    st.error("This page must be opened through the GAGS Home entry point, which handles global sign-in and role routing.")
else:
    actor_sub = str(getattr(user, "sub", "") or "").strip()
    actor_name = str(getattr(user, "name", "") or "").strip()
    if actor_name:
        st.success("You are signed in to GAGS as " + actor_name + ".")
        st.caption("Your sign-in stays active across GAGS pages. Sign out when you want to switch accounts.")
        if st.button("Sign out of GAGS", key="gags_intake_logout"):
            st.logout()
    if not actor_sub or not actor_name:
        st.error("Your OIDC profile must provide a stable subject and display name before GAGS can register a case.")
    else:
        if not st.session_state.get("gags_intake_armed", False):
            st.caption("Your sign-in is active. GAGS opens the form only when you choose to start a submission. Your identity provider may reuse its browser session instead of asking you to verify again.")
            if st.button("Start one submission as " + actor_name, type="primary", key="gags_intake_start"):
                st.session_state["gags_intake_armed"] = True
                st.rerun()
        else:
            st.markdown("### First, route your submission")
            route_left, route_right = st.columns(2, gap="large")
            with route_left:
                contributor_type = st.selectbox(
                    "I am submitting as",
                    submission_reports.CONTRIBUTOR_TYPES,
                    help="This records your contributor group. It does not grant staff or administrator access.",
                    key="gags_intake_contributor_type",
                )
                submission_type = st.selectbox(
                    "What are you registering?",
                    submission_reports.SUBMISSION_TYPES,
                    format_func=submission_reports.SUBMISSION_TYPE_LABELS.get,
                    help="Choose the stage and form of the submission. The assessment remains evidence-led.",
                    key="gags_intake_pathway",
                )
                innovation_domain = st.selectbox(
                    "Primary innovation domain",
                    submission_reports.INNOVATION_DOMAINS,
                    help="Choose the main field. Cross-sector work can be described in the form below.",
                    key="gags_intake_domain",
                )
            with route_right:
                default_technical = "AI software" if innovation_domain.startswith("AI,") else (
                    "Hardware / IoT" if innovation_domain.startswith(("Hardware,", "Manufacturing,", "Energy,", "Infrastructure,")) else "Conventional software"
                )
                technical_index = KINDS.index(default_technical) if default_technical in KINDS else 0
                innovation_kind = st.selectbox(
                    "Technical assessment profile",
                    KINDS,
                    index=technical_index,
                    help="This selects technical checks; it is separate from the broader innovation domain above.",
                    key="gags_intake_technical_profile",
                )
                ai_involvement = st.selectbox(
                    "Does the submission use or propose AI or machine learning?",
                    ("Yes", "No", "Not sure; assess whether AI is involved"),
                    index=0 if innovation_kind in ("AI software", "AI-enabled hardware") or innovation_domain.startswith("AI,") else 1,
                    help="If uncertain, choose the third option. GAGS will route the case through AI assurance screening.",
                    key="gags_intake_ai_involvement",
                )
                physical_involvement = st.selectbox(
                    "Does it include a physical product, equipment, material or operating process?",
                    ("Yes", "No", "Not sure; include physical safety screening"),
                    help="Select ‘Not sure’ if a physical component or real-world hazard may be involved.",
                    key="gags_intake_physical_involvement",
                )
                health_involvement = st.selectbox(
                    "Does it affect human health, clinical care, diagnosis, treatment or health data?",
                    ("Yes", "No", "Not sure; include health assurance screening"),
                    index=0 if innovation_domain.startswith("Health,") else 1,
                    key="gags_intake_health_involvement",
                )

            ai_required = (
                ai_involvement != "No"
                or innovation_kind in ("AI software", "AI-enabled hardware")
                or innovation_domain.startswith("AI,")
            )
            physical_system = physical_involvement != "No" or innovation_kind in ("Hardware / IoT", "AI-enabled hardware")
            health_related = health_involvement != "No" or innovation_domain.startswith("Health,")
            if ai_required and ai_involvement == "No":
                st.warning("The selected AI system type or domain triggers AI assurance. GAGS will treat this case as requiring AI screening even though you selected ‘No’.")
            if physical_system and physical_involvement == "No":
                st.info("The selected hardware technical profile triggers physical safety questions even though you selected ‘No’.")
            if health_related and health_involvement == "No":
                st.warning("The selected health domain triggers health-related assurance questions even though you selected ‘No’.")

            st.markdown("### Complete the GAGS registration dossier")
            st.caption("The dossier is structured so GAGS can set the right scientific, safety, fairness, regulatory and implementation investigations. Answer ‘Not yet known’ where needed; do not guess or claim evidence you do not have.")
            st.markdown('<div class="gags-note"><strong>GAGS Humanitas lens:</strong> every submission is considered through the Compact’s seven principles — Human Dignity, Solidarity, Subsidiarity, the Common Good, the Universal Destination of Goods, Truth and the Integral Person. AI submissions also enter the dedicated AI assurance pathway. This registration records your perspective; it does not certify compliance or replace independent review.</div>', unsafe_allow_html=True)
            with st.form("gags_submission_intake", clear_on_submit=False):
                purpose_tab, evidence_tab, technical_tab, governance_tab, humanitas_tab, delivery_tab = st.tabs((
                    "1 · Purpose and context", "2 · Claims and evidence", "3 · System and AI", "4 · Risk and governance", "5 · Humanitas", "6 · Validation and adoption",
                ))
                with purpose_tab:
                    title = st.text_input("Name of the idea, venture, innovation or research *", max_chars=180)
                    category = st.text_input("Sector or specific field *", max_chars=120, placeholder="For example: primary care, smallholder farming, rural power, student learning")
                    summary = st.text_area("Describe it in plain language *", max_chars=1200, height=100, help="What is it, what does it do, and what makes it different?")
                    affiliation = st.text_input("Institution, organisation or community affiliation *", max_chars=300, placeholder="Enter ‘independent’ or ‘not yet decided’ if applicable")
                    problem = st.text_area("Problem or research question *", max_chars=6000, height=130)
                    proposal = st.text_area("Proposed approach, method or operating principle *", max_chars=6000, height=130)
                    intended_benefit = st.text_area("Who may benefit, and what change do you expect? *", max_chars=4000, height=100)
                    use_context = st.text_area("Where and under what conditions will it be used? *", max_chars=1500, height=90, help="Describe the real setting, infrastructure, operating conditions and constraints.")
                    target_users = st.text_area("Who will use it or be affected by it? *", max_chars=1500, height=90, help="Include intended users, affected communities and groups that may be excluded.")
                    geography = st.text_input("Intended location or population *", max_chars=500, placeholder="State, community, institution, country or ‘not yet decided’")
                    alternatives = st.text_area("What is done today, and what alternatives already exist? *", max_chars=2000, height=90)

                with evidence_tab:
                    maturity = st.selectbox("Current development stage *", submission_reports.MATURITY_STAGES)
                    evidence_available = st.multiselect("Evidence already available *", submission_reports.EVIDENCE_TYPES, help="Select all that apply. Select ‘None yet’ if no evidence has been generated.")
                    claims_to_test = st.text_area("What specific claims should GAGS test? *", max_chars=3000, height=100, help="Write claims that could be checked, not only broad aspirations.")
                    success_metrics = st.text_area("What measurable results would count as success? *", max_chars=2000, height=90)
                    evidence_summary = st.text_area("Summarise the evidence and where it came from *", max_chars=3000, height=110, help="If evidence is not yet available, say so. Later, attach source material through the evidence workflow.")
                    limitations = st.text_area("What is not yet proven, and what limitations are already known? *", max_chars=2500, height=100)
                    validation_plan = st.text_area("How should the key claims be validated, and by whom? *", max_chars=2500, height=100)

                with technical_tab:
                    technical_explanation = st.text_area("Describe the main components, workflow or research method *", max_chars=3000, height=110)
                    if ai_required:
                        st.markdown("**AI assurance routing**")
                        ai_role = st.selectbox("What role would AI play? *", ("Prediction or classification", "Recommendation or decision support", "Automated decision or action", "Generative content", "Perception or sensing", "Optimisation or control", "Research analysis only", "Not yet known"))
                        ai_inputs_outputs = st.text_area("What data goes into the AI system, and what output does it produce? *", max_chars=2500, height=100)
                        ai_evaluation = st.text_area("What evaluation data, testing or performance evidence exists? *", max_chars=2500, height=100)
                        ai_human_control = st.text_area("When can a person inspect, challenge, override or stop an AI output? *", max_chars=1800, height=90)
                    else:
                        ai_role = ai_inputs_outputs = ai_evaluation = ai_human_control = "Not applicable; AI not declared"
                        st.info("AI is not currently declared. GAGS may still identify an AI component during scope confirmation and add the required AI assurance work.")
                    if physical_system:
                        st.markdown("**Physical system and safety routing**")
                        physical_hazards = st.text_area("Could it injure people, damage property, affect the environment or disrupt essential services? Describe hazards or say ‘not yet assessed’. *", max_chars=2000, height=90)
                        failure_modes = st.text_area("What happens if it fails, behaves unexpectedly or is used incorrectly? *", max_chars=2000, height=90)
                    else:
                        physical_hazards = failure_modes = "Not applicable; no physical system declared"
                    if health_related:
                        st.markdown("**Health-specific routing**")
                        health_claims = st.text_area("Does it make a diagnostic, treatment, prevention or health decision claim? State the claim or ‘none’. *", max_chars=1800, height=85)
                        human_subjects = st.text_area("Will it involve patients, human participants, clinical records or biological samples? Explain or say ‘not yet known’. *", max_chars=1500, height=85)
                        clinical_evidence = st.text_area("What clinical, laboratory or field evidence exists, and what approvals are in place? *", max_chars=2000, height=90)
                    else:
                        health_claims = human_subjects = clinical_evidence = "Not applicable; health domain not selected"

                with governance_tab:
                    data_categories = st.text_area("What data, materials or resources does it use? Note personal, sensitive, child, health, financial, biometric or location data. *", max_chars=2000, height=100, help="Do not enter actual personal records, patient details, passwords or confidential data.")
                    data_handling = st.text_area("How are data, access, consent, retention and security handled? *", max_chars=2000, height=100, help="If these arrangements have not been designed, state that clearly.")
                    human_oversight = st.text_area("Who remains accountable, and what meaningful human oversight is provided? *", max_chars=1800, height=90)
                    inclusion = st.text_area("How could access, performance or harm differ across gender, disability, age, language, income or location? *", max_chars=1800, height=90)
                    harm_if_failure = st.text_area("What is the most serious credible consequence of failure or misuse? *", max_chars=1800, height=90)
                    risk_mitigations = st.text_area("What safeguards, incident response or redress are planned? *", max_chars=2000, height=100)
                    misuse_and_security = st.text_area("How could it be misused or attacked, and what security controls or response are planned? *", max_chars=2000, height=95)
                    human_research = st.text_area("Does it involve people, identifiable information, animals or biological materials? Describe consent and approvals, or say ‘none / not yet assessed’. *", max_chars=1800, height=90)
                    environmental_impact = st.text_area("Could it affect the environment, natural resources or essential infrastructure? Describe likely effects or say ‘not yet assessed’. *", max_chars=1500, height=85)
                    regulatory_status = st.text_area("Relevant laws, standards, licences or regulatory approvals; state status or ‘not yet assessed’. *", max_chars=2000, height=90)
                    ethics_status = st.text_area("Ethics review, community consultation, consent or institutional approval; state status or ‘not applicable / not yet assessed’. *", max_chars=1800, height=90)
                    ip_status = st.text_area("Who owns or may own the intellectual property, and are there third-party dependencies? *", max_chars=1500, height=85)

                with humanitas_tab:
                    st.markdown("#### Reflect on the people and communities affected")
                    st.caption("These questions follow the seven Humanitas AI Compact principles. Describe the actual people, power relationships and local context involved; if the answer is not yet known, say so and GAGS will treat it as an evidence gap.")
                    humanitas_answers = {}
                    for principle in submission_reports.HUMANITAS_PRINCIPLES:
                        st.markdown("**" + principle["label"] + "**")
                        st.caption(principle["prompt"])
                        humanitas_answers[principle["key"]] = st.text_area(
                            "Your reflection *",
                            max_chars=2000,
                            height=95,
                            key="gags_humanitas_" + principle["key"],
                        )

                with delivery_tab:
                    adoption_path = st.text_area("How could it be adopted, delivered or commercialised? Who decides and who pays? *", max_chars=2200, height=95)
                    operating_requirements = st.text_area("What equipment, skills, infrastructure, data, partners or approvals are needed to operate it? *", max_chars=2000, height=90)
                    sustainability = st.text_area("What are the main costs and how could operation be sustained over time? *", max_chars=1800, height=90)
                    support_needed = st.text_area("What support do you need from the Centre? *", max_chars=1500, height=85, help="Examples: scientific validation, prototype facilities, regulatory advice, IP support, mentors, user testing or industry access.")
                    team_capability = st.text_area("What skills or partners are already available, and what capability is missing? *", max_chars=1500, height=85)
                    gags_question = st.text_area("What is the most important question you want GAGS to answer? *", max_chars=1200, height=80)

                st.caption("Registration is a claim record, not proof of performance or approval. GAGS will preserve what you declared, identify evidence gaps and set the assessment pathway. Do not submit personal data or confidential source files in these text fields.")
                submitter_attestation = st.checkbox("I confirm that I am authorised to submit this material, that my answers are accurate to the best of my knowledge, and that I have not entered another person's sensitive personal information.")
                submit = st.form_submit_button("Register the structured submission with GAGS", type="primary", use_container_width=True)

            if submit:
                try:
                    intake_profile = {
                        "schema_version": submission_reports.REGISTRATION_PROFILE_SCHEMA,
                        "innovation_domain": innovation_domain,
                        "technical_profile": innovation_kind,
                        "technical_explanation": technical_explanation,
                        "ai_involvement": ai_involvement,
                        "ai_assurance_required": bool(ai_required),
                        "physical_involvement": physical_involvement,
                        "health_involvement": health_involvement,
                        "physical_system": bool(physical_system),
                        "health_related": bool(health_related),
                        "context": {
                            "summary": summary, "affiliation": affiliation, "use_context": use_context,
                            "target_users": target_users, "geography": geography,
                            "alternatives": alternatives, "maturity": maturity,
                        },
                        "evidence": {
                            "available": evidence_available, "claims_to_test": claims_to_test,
                            "success_metrics": success_metrics, "summary": evidence_summary,
                            "limitations": limitations, "validation_plan": validation_plan,
                        },
                        "ai_assurance": {
                            "role": ai_role, "inputs_outputs": ai_inputs_outputs,
                            "evaluation": ai_evaluation, "human_control": ai_human_control,
                        },
                        "physical_safety": {"hazards": physical_hazards, "failure_modes": failure_modes},
                        "health_assurance": {
                            "claims": health_claims, "human_subjects": human_subjects,
                            "clinical_evidence": clinical_evidence,
                        },
                        "governance": {
                            "data_categories": data_categories, "data_handling": data_handling,
                            "human_oversight": human_oversight, "inclusion": inclusion,
                            "harm_if_failure": harm_if_failure, "risk_mitigations": risk_mitigations,
                            "misuse_and_security": misuse_and_security,
                            "human_research": human_research,
                            "environmental_impact": environmental_impact,
                            "regulatory_status": regulatory_status, "ethics_status": ethics_status,
                            "ip_status": ip_status,
                        },
                        "humanitas": humanitas_answers,
                        "implementation": {
                            "adoption_path": adoption_path,
                            "operating_requirements": operating_requirements,
                            "sustainability": sustainability, "support_needed": support_needed,
                            "team_capability": team_capability,
                        },
                        "gags_question": gags_question,
                        "submitter_attestation": submitter_attestation,
                    }
                    submission_reports.validate_registration_profile(intake_profile)
                    receipt = submission_reports.create_intake_case(
                        database_path(), actor_sub=actor_sub, actor_name=actor_name,
                        submission_type=submission_type, title=title, problem=problem,
                        proposal=proposal, intended_benefit=intended_benefit,
                        innovation_kind=innovation_kind, declared_ai=ai_required,
                        category=category, contributor_type=contributor_type,
                        innovation_domain=innovation_domain, intake_profile=intake_profile,
                    )
                    st.session_state["gags_selected_project"] = receipt["project_id"]
                    st.session_state["gateway_project"] = receipt["project_id"]
                    st.session_state["studio_project"] = receipt["project_id"]
                    st.session_state["gateway_version_" + receipt["project_id"]] = receipt["version_id"]
                    st.session_state["gags_intake_receipt"] = receipt["case_id"]
                    st.session_state["gags_intake_armed"] = False
                    st.rerun()
                except (ValueError, PermissionError, OSError, sqlite3.Error) as exc:
                    st.error("GAGS could not register this submission: " + str(exc))

receipt_id = st.session_state.pop("gags_intake_receipt", None)
if receipt_id:
    st.success("GAGS submission registered successfully. Your case ID is " + receipt_id + ".")

st.markdown('<div class="gags-section-title">My GAGS dashboard</div>', unsafe_allow_html=True)
st.caption("Only submissions registered under your signed-in identity appear here. Internal assessment notes and other people’s cases are not shown.")
if authenticated and actor_sub:
    try:
        my_cases = submission_reports.list_my_cases(database_path(), actor_sub)
    except (ValueError, PermissionError, OSError, sqlite3.Error) as exc:
        my_cases = []
        st.error("GAGS could not load your submissions: " + str(exc))
    metric_cols = st.columns(3)
    metric_cols[0].metric("Your submissions", len(my_cases))
    metric_cols[1].metric("AI assurance cases", sum(bool(row["declared_ai"]) for row in my_cases))
    released_count = 0
    for own_case in my_cases:
        try:
            released_count += bool(submission_reports.list_reports(database_path(), own_case["case_id"], actor_sub=actor_sub))
        except (ValueError, PermissionError):
            continue
    metric_cols[2].metric("Reports released", released_count)
    if my_cases:
        case_labels = {
            row["case_id"]: f"{row['title']} · {row['case_id']} · {row['status'].replace('_', ' ').title()}"
            for row in my_cases
        }
        selected_case_id = st.selectbox("Your cases", list(case_labels), format_func=case_labels.get, key="submitter_dashboard_case")
        selected_case = next(row for row in my_cases if row["case_id"] == selected_case_id)
        st.markdown("### " + selected_case["title"])
        pathway_label = submission_reports.SUBMISSION_TYPE_LABELS.get(selected_case["submission_type"], selected_case["submission_type"].replace("_", " ").title())
        st.caption(f"{pathway_label} · {selected_case.get('innovation_domain', 'Domain not recorded')} · submitted {selected_case['created_at'][:10]} · case {selected_case['case_id']}")
        status_labels = {
            "submitted": "Received by GAGS · awaiting Centre assessment",
            "accepted_for_next_stage": "Accepted for the next controlled stage",
            "changes_requested": "Changes requested before the next stage",
            "not_recommended": "Not recommended to proceed at this time",
        }
        st.info(status_labels.get(selected_case["status"], selected_case["status"].replace("_", " ").title()))
        with st.expander("Your submission details", expanded=False):
            st.markdown("**Plain-language summary**")
            try:
                registration = json.loads(selected_case.get("intake_profile_json") or "{}")
                st.write(registration.get("context", {}).get("summary", "Not recorded"))
            except (TypeError, ValueError):
                registration = {}
                st.error("GAGS could not read the saved registration dossier. Contact the Centre before relying on it.")
            st.markdown("**Problem or research question**")
            st.write(selected_case["problem"])
            st.markdown("**Proposed approach**")
            st.write(selected_case["proposal"])
            st.markdown("**Intended benefit**")
            st.write(selected_case["intended_benefit"])
            st.markdown("**Structured GAGS registration answers**")
            if registration:
                render_registration_answers(st, registration)
        reports = submission_reports.list_reports(database_path(), selected_case_id, actor_sub=actor_sub)
        if reports:
            report = reports[0]
            if report["integrity"] == "verified":
                st.success("Your shareable GAGS report is ready.")
                st.download_button(
                    "Download your GAGS report",
                    report["markdown"],
                    file_name=selected_case_id + "_submitter_report.md",
                    mime="text/markdown",
                    key="submitter_report_" + selected_case_id,
                )
                with st.expander("Preview report"):
                    st.markdown(report["markdown"])
            else:
                st.error("GAGS detected an integrity problem in the released report. Contact the Centre before relying on it.")
        else:
            st.caption("Your shareable report will appear here after assessment, independent review and authorised release.")
    else:
        st.info("You have not registered a GAGS submission under this account yet.")

st.markdown('<div class="gags-section-title">What the Centre will do</div>', unsafe_allow_html=True)
cols = st.columns(3, gap="medium")
for column, label, title, detail in (
    (cols[0], "STEP 02", "Confirm scope and version", "The Centre checks what is being assessed and preserves the relevant version."),
    (cols[1], "STEP 03", "Investigate and assure", "GAGS examines scientific claims, risks, safeguards and AI evidence where applicable."),
    (cols[2], "STEP 04", "Review and report", "An independent reviewer records the decision. You receive a shareable brief when released."),
):
    with column:
        st.markdown(f'<div class="gags-panel"><div class="gags-panel-label">{label}</div><div class="gags-panel-title">{title}</div><p class="gags-panel-text">{detail}</p></div>', unsafe_allow_html=True)
