"""Signed-in, self-service application to join the GAGS expert pool."""

from datetime import datetime
import html

import streamlit as st

from gags_platform.flow_ui import inject_workflow_style, render_hero
from gags_platform.identity import (
    identity_email,
    identity_email_verified,
    identity_issuer,
    identity_key,
)
from gags_vic.workflow.expert_governance import DOMAINS, application_for, submit_application
from gags_vic.workflow.venture_sync import database_path, inspect_database

st.set_page_config(
    page_title="GAGS | Expert Onboarding",
    page_icon="🧭",
    layout="wide",
)
inject_workflow_style()

# World-class white-background, centered editorial styling
st.markdown(
    """
    <style>
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }

        [data-testid="stMainBlockContainer"] {
            max-width: 840px !important;
            margin: 0 auto !important;
            padding: 2.25rem 1.5rem 5rem 1.5rem !important;
        }

        .gags-section-eyebrow {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #475569;
            margin: 2rem 0 0.35rem 0;
        }

        .gags-section-title {
            font-size: 1.35rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #0F172A;
            margin: 0 0 0.5rem 0;
        }

        .gags-section-lead {
            font-size: 0.95rem;
            line-height: 1.6;
            color: #475569;
            margin: 0 0 1.25rem 0;
        }

        .gags-identity-bar {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem 1.5rem;
            align-items: center;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.8rem 1.1rem;
            margin: 0.75rem 0 1.25rem 0;
            font-size: 0.86rem;
            color: #334155;
        }

        .gags-steps-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
            gap: 0.75rem;
            margin: 0.75rem 0 1.25rem 0;
        }

        .gags-step-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 0.95rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        }

        .gags-step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 22px;
            height: 22px;
            border-radius: 999px;
            background: #0F172A;
            color: #FFFFFF;
            font-size: 0.75rem;
            font-weight: 700;
            margin-bottom: 0.5rem;
        }

        .gags-step-title {
            font-size: 0.85rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.25rem;
        }

        .gags-step-copy {
            font-size: 0.78rem;
            line-height: 1.45;
            color: #475569;
        }

        .gags-status-banner {
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #0F172A;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin: 1.25rem 0;
        }

        .gags-status-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: #64748B;
            font-weight: 700;
        }

        .gags-status-value {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.15rem;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF !important;
            border-color: #E2E8F0 !important;
            border-radius: 14px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04) !important;
        }

        .stTextInput input,
        .stTextArea textarea,
        .stNumberInput input,
        [data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border-color: #CBD5E1 !important;
            border-radius: 10px !important;
            color: #0F172A !important;
        }

        .stTextInput input:focus,
        .stTextArea textarea:focus,
        .stNumberInput input:focus {
            border-color: #0F172A !important;
            box-shadow: 0 0 0 1px #0F172A !important;
        }

        .stButton > button[kind="primary"] {
            background-color: #0F172A !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.65rem 1.35rem !important;
            font-weight: 600 !important;
            width: 100%;
        }

        .stButton > button[kind="primary"]:hover {
            background-color: #1E293B !important;
        }

        .stButton > button:not([kind="primary"]) {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 10px !important;
        }

        hr {
            border-color: #E2E8F0 !important;
            margin: 1.75rem 0 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

render_hero(
    "GAGS · Expert onboarding",
    "Expert onboarding guide and application",
    "For qualified researchers and practitioners contributing specialist review to GAGS. "
    "Centre verification and a separate assignment are required before any case access.",
)

user = getattr(st, "user", None)
if not (user is not None and getattr(user, "is_logged_in", False)):
    st.error("Sign in through the GAGS home page before applying.")
    st.stop()

email = identity_email(user)
if not email or not identity_email_verified(user):
    st.error("A verified email address from your sign-in provider is required for expert onboarding.")
    st.stop()

try:
    subject, issuer = identity_key(user), identity_issuer(user)
except ValueError:
    st.error("GAGS needs a verified OIDC issuer and subject for this application.")
    st.stop()

display_name = str(getattr(user, "name", "GAGS expert"))
st.markdown(
    f"""
    <div class="gags-identity-bar">
        <span><strong>Applicant:</strong> {html.escape(display_name)}</span>
        <span><strong>Verified email:</strong> {html.escape(email)}</span>
        <span><strong>Provider:</strong> {html.escape(str(issuer))}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

db = database_path()
ok, reason = inspect_database(db)
if not ok:
    st.error(reason)
    st.stop()

profile = application_for(db, subject)

# Onboarding guide
st.markdown('<div class="gags-section-eyebrow">Process</div>', unsafe_allow_html=True)
st.markdown('<div class="gags-section-title">How to apply</div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="gags-steps-grid">
        <div class="gags-step-card">
            <div class="gags-step-num" aria-hidden="true">1</div>
            <div class="gags-step-title">Check your fit</div>
            <div class="gags-step-copy">Relevant training or practical experience supported by verifiable references.</div>
        </div>
        <div class="gags-step-card">
            <div class="gags-step-num" aria-hidden="true">2</div>
            <div class="gags-step-title">Prepare evidence</div>
            <div class="gags-step-copy">DOIs, public profiles, credentials, patents, or technical reports.</div>
        </div>
        <div class="gags-step-card">
            <div class="gags-step-num" aria-hidden="true">3</div>
            <div class="gags-step-title">Complete profile</div>
            <div class="gags-step-copy">Select domain, specialties, availability, and conflict disclosures.</div>
        </div>
        <div class="gags-step-card">
            <div class="gags-step-num" aria-hidden="true">4</div>
            <div class="gags-step-title">Centre review</div>
            <div class="gags-step-copy">Administrators verify evidence; submitting does not grant case access.</div>
        </div>
        <div class="gags-step-card">
            <div class="gags-step-num" aria-hidden="true">5</div>
            <div class="gags-step-title">Assignment</div>
            <div class="gags-step-copy">Separate Case or Venture Reviewer appointment unlocks assigned work.</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("What will I be asked to do as a reviewer?", expanded=False):
    st.markdown(
        "- **Case Reviewer:** Examines only the assigned submission and specialist question, checks "
        "for case-specific conflicts, cites evidence inspected, notes limitations, and submits a "
        "reasoned recommendation to the Centre.\n"
        "- **Venture Reviewer:** Holds broader venture-scoped access and may participate in the "
        "independent review.\n\n"
        "Neither role constitutes regulatory approval or authorisation to deploy an innovation."
    )

if profile:
    status_labels = {
        "pending": "Pending Centre verification",
        "approved": "Approved expert",
        "changes_requested": "Changes requested",
        "declined": "Not approved",
        "suspended": "Access suspended",
    }
    raw_status = str(profile.get("status", ""))
    status_text = status_labels.get(raw_status, raw_status or "Unknown")
    note_html = (
        f"<div style='margin-top:0.6rem;color:#334155;'><strong>Centre note:</strong> "
        f"{html.escape(str(profile['application_note']))}</div>"
        if profile.get("application_note")
        else ""
    )
    st.markdown(
        f"""
        <div class="gags-status-banner">
            <div class="gags-status-label">Application status</div>
            <div class="gags-status-value">{html.escape(status_text)}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
    if raw_status == "changes_requested":
        st.caption(
            "Submitting the form below updates your existing application rather than creating a "
            "duplicate record."
        )
    else:
        st.caption(
            "Approval registers your expertise. A Centre administrator must separately assign a "
            "venture or individual GAGS case."
        )
    if raw_status in ("approved", "suspended"):
        st.stop()

st.divider()

# Profile & evidence
st.markdown('<div class="gags-section-eyebrow">Verification</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="gags-section-title">Expert profile and evidence for verification</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="gags-section-lead">Provide references the Centre can verify—such as '
    "publications with DOIs, institutional profiles, credential registries, patents, or technical "
    "reports. Do not enter passwords, national ID numbers, or confidential third-party records.</div>",
    unsafe_allow_html=True,
)

reference_count_key = "gags_expert_reference_count"
if reference_count_key not in st.session_state:
    st.session_state[reference_count_key] = 1

add_col, remove_col, count_col = st.columns([1.4, 1.1, 2.5], vertical_alignment="center")
if add_col.button("+ Add another reference", key="gags_expert_add_ref"):
    st.session_state[reference_count_key] = min(6, int(st.session_state[reference_count_key]) + 1)
    st.rerun()
if remove_col.button(
    "− Remove last",
    key="gags_expert_remove_ref",
    disabled=st.session_state[reference_count_key] <= 1,
):
    st.session_state[reference_count_key] = max(1, int(st.session_state[reference_count_key]) - 1)
    st.rerun()
count_col.caption(
    f"Add 1 to 6 checkable references. Currently listed: {st.session_state[reference_count_key]}."
)

with st.container(border=True):
    col1, col2 = st.columns(2)
    domain = col1.selectbox("Primary review domain", DOMAINS)
    years = col2.number_input("Years of relevant experience", min_value=0, max_value=60, value=0)

    expertise_text = st.text_area(
        "Specific expertise areas (one per line)",
        placeholder="For example:\nmodel validation\nclinical decision support\ncalibration and uncertainty",
    )
    qualifications = st.text_area(
        "Qualifications and relevant professional credentials",
        max_chars=3000,
        placeholder="Degrees, chartered/board status, issuing bodies, and key evaluation roles.",
    )

    st.markdown("#### Evidence references the Centre can verify")
    st.caption(
        "List each source separately. Public URLs, DOIs, registry identifiers, or report links "
        "help administrators verify your record."
    )
    reference_types = (
        "Publication or research output",
        "Professional qualification or licence",
        "Institutional or professional profile",
        "Patent or intellectual property record",
        "Project, technical report or evaluation",
        "Other checkable evidence",
    )
    evidence_references = []
    for index in range(int(st.session_state[reference_count_key])):
        with st.container(border=True):
            st.markdown(f"**Reference {index + 1}**")
            ref_type = st.selectbox(
                "Evidence type",
                reference_types,
                key=f"gags_expert_ref_type_{index}",
            )
            r_col1, r_col2 = st.columns([2, 1])
            ref_title = r_col1.text_input(
                "Title, credential, or record name",
                max_chars=160,
                key=f"gags_expert_ref_title_{index}",
            )
            ref_year = r_col2.text_input(
                "Year (optional)",
                max_chars=4,
                key=f"gags_expert_ref_year_{index}",
            )
            ref_issuer = st.text_input(
                "Publisher, issuing institution, or organisation",
                max_chars=160,
                key=f"gags_expert_ref_issuer_{index}",
            )
            ref_locator = st.text_input(
                "Public URL, DOI, registry, or verification identifier",
                max_chars=300,
                key=f"gags_expert_ref_locator_{index}",
            )
            ref_note = st.text_input(
                "What should the Centre verify? (optional)",
                max_chars=200,
                key=f"gags_expert_ref_note_{index}",
            )
            evidence_references.append(
                {
                    "type": ref_type,
                    "title": ref_title.strip(),
                    "issuer": ref_issuer.strip(),
                    "year": ref_year.strip(),
                    "locator": ref_locator.strip(),
                    "note": ref_note.strip(),
                }
            )

    aff_col, avail_col = st.columns(2)
    affiliation = aff_col.text_input(
        "Current affiliation or independent practice",
        max_chars=500,
    )
    availability = avail_col.text_input(
        "Availability and typical review capacity",
        max_chars=500,
        placeholder="For example: up to two case reviews per month",
    )

    conflicts = st.text_area(
        "Conflict-of-interest declaration",
        max_chars=2000,
        placeholder=(
            "Disclose financial, supervisory, institutional, or competing interests—or enter "
            "'None identified'."
        ),
    )
    confidentiality = st.checkbox(
        "I will protect case materials, disclose assignment-specific conflicts, and recuse myself "
        "if independence is compromised."
    )
    st.caption(
        "Submitted records are retained by GAGS for expert governance, verification, and audit "
        "purposes."
    )
    submitted = st.button("Submit expert profile for Centre verification", type="primary")

if submitted:
    try:
        specialties = [line.strip() for line in expertise_text.splitlines() if line.strip()]
        missing_refs = [
            str(index + 1)
            for index, item in enumerate(evidence_references)
            if not item["title"] or not item["issuer"] or not item["locator"]
        ]
        if missing_refs:
            raise ValueError(
                "Complete the title, issuing organisation, and public verification link or "
                "identifier for reference(s): " + ", ".join(missing_refs) + "."
            )

        current_year = datetime.now().year
        invalid_years = [
            str(index + 1)
            for index, item in enumerate(evidence_references)
            if item["year"]
            and (not item["year"].isdigit() or not (1950 <= int(item["year"]) <= current_year))
        ]
        if invalid_years:
            raise ValueError(
                f"Enter a valid four-digit year (1950–{current_year}) for reference(s): "
                + ", ".join(invalid_years)
                + "."
            )

        evidence_refs = "\n\n".join(
            f"Reference {index + 1}\nType: {item['type']}\nTitle: {item['title']}\n"
            f"Issuer: {item['issuer']}\nYear: {item['year'] or 'Not provided'}\n"
            f"Verification: {item['locator']}\nCentre check: {item['note'] or 'Not specified'}"
            for index, item in enumerate(evidence_references)
        )
        submit_application(
            db,
            subject=subject,
            display_name=display_name,
            email=email,
            issuer=issuer,
            primary_domain=domain,
            specialties=specialties,
            qualifications=qualifications,
            experience_years=years,
            evidence_refs=evidence_refs,
            affiliation=affiliation,
            availability=availability,
            conflict_declaration=conflicts,
            confidentiality_attested=confidentiality,
        )
        st.success(
            "Your profile is submitted for Centre verification. It will not receive case access "
            "until an administrator approves it and makes a separate assignment."
        )
        st.rerun()
    except (ValueError, PermissionError, OSError) as exc:
        st.error(str(exc))