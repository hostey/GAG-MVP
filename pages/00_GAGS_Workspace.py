"""Step 01 of the GAGS case pathway: authenticated innovation intake."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

import streamlit as st

from gags_assurance import submission_reports
from gags_orchestrator.gateway import KINDS
from gags_platform.flow_ui import (
    inject_gags_white_style,
    inject_workflow_style,
    render_flow,
    render_hero,
)
from gags_platform.registration_display import render_registration_answers
from gags_vic.workflow.venture_sync import database_path

STATUS_LABELS = {
    "submitted": ("Received by GAGS · awaiting Centre assessment", "status-info"),
    "accepted_for_next_stage": ("Accepted for the next controlled stage", "status-success"),
    "changes_requested": ("Changes requested before the next stage", "status-warning"),
    "not_recommended": ("Not recommended to proceed at this time", "status-danger"),
}

NEXT_STEPS = (
    (
        "STEP 02",
        "Confirm scope and version",
        "The Centre checks what is being assessed and preserves the relevant version.",
    ),
    (
        "STEP 03",
        "Investigate and assure",
        "GAGS examines scientific claims, risks, safeguards and AI evidence where applicable.",
    ),
    (
        "STEP 04",
        "Review and report",
        "An independent reviewer records the decision. You receive a shareable brief when released.",
    ),
)

INVOLVEMENT_OPTIONS = ("Yes", "No", "Not sure; assess whether AI is involved")
PHYSICAL_OPTIONS = ("Yes", "No", "Not sure; include physical safety screening")
HEALTH_OPTIONS = ("Yes", "No", "Not sure; include health assurance screening")
AI_ROLES = (
    "Prediction or classification",
    "Recommendation or decision support",
    "Automated decision or action",
    "Generative content",
    "Perception or sensing",
    "Optimisation or control",
    "Research analysis only",
    "Not yet known",
)

DESIGN_SYSTEM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

:root {
    --gags-bg: #f6f8fb;
    --gags-surface: #ffffff;
    --gags-surface-subtle: #f8fafc;
    --gags-ink: #0f172a;
    --gags-ink-secondary: #475569;
    --gags-ink-muted: #64748b;
    --gags-border: #e2e8f0;
    --gags-border-strong: #cbd5e1;
    --gags-accent: #0f4c81;
    --gags-accent-hover: #0b3a63;
    --gags-accent-soft: #eff6ff;
    --gags-success-bg: #ecfdf5;
    --gags-success-border: #a7f3d0;
    --gags-success-ink: #065f46;
    --gags-warning-bg: #fffbeb;
    --gags-warning-border: #fde68a;
    --gags-warning-ink: #92400e;
    --gags-danger-bg: #fef2f2;
    --gags-danger-border: #fecaca;
    --gags-danger-ink: #991b1b;
    --gags-radius-sm: 8px;
    --gags-radius-md: 12px;
    --gags-radius-lg: 16px;
    --gags-shadow-xs: 0 1px 2px rgba(15, 23, 42, 0.04);
    --gags-shadow-sm: 0 4px 12px -2px rgba(15, 23, 42, 0.06), 0 2px 4px -2px rgba(15, 23, 42, 0.04);
    --gags-shadow-md: 0 12px 28px -6px rgba(15, 23, 42, 0.08), 0 4px 10px -4px rgba(15, 23, 42, 0.04);
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: var(--gags-ink);
    -webkit-font-smoothing: antialiased;
}

.stApp {
    background:
        radial-gradient(1200px 420px at 50% -8%, rgba(15, 76, 129, 0.07), transparent 65%),
        var(--gags-bg);
}

.block-container {
    max-width: 1180px !important;
    padding-top: 2rem !important;
    padding-bottom: 4rem !important;
}

h1, h2, h3, h4, .gags-section-title, .gags-panel-title {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    letter-spacing: -0.02em;
    color: var(--gags-ink);
}

/* Top utility bar */
.gags-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 14px 20px;
    margin: 18px 0 22px;
    background: var(--gags-surface);
    border: 1px solid var(--gags-border);
    border-radius: var(--gags-radius-md);
    box-shadow: var(--gags-shadow-xs);
}
.gags-identity {
    display: flex;
    align-items: center;
    gap: 12px;
    min-width: 0;
}
.gags-avatar {
    width: 36px;
    height: 36px;
    border-radius: 999px;
    background: var(--gags-accent-soft);
    color: var(--gags-accent);
    border: 1px solid rgba(15, 76, 129, 0.18);
    display: grid;
    place-items: center;
    font-weight: 700;
    font-size: 0.875rem;
    flex-shrink: 0;
}
.gags-identity-title {
    font-size: 0.92rem;
    font-weight: 600;
    color: var(--gags-ink);
    line-height: 1.3;
}
.gags-identity-sub {
    font-size: 0.8rem;
    color: var(--gags-ink-muted);
    line-height: 1.35;
}

/* Surface cards & notes */
.gags-surface-card {
    background: var(--gags-surface);
    border: 1px solid var(--gags-border);
    border-radius: var(--gags-radius-lg);
    padding: 22px 24px;
    box-shadow: var(--gags-shadow-sm);
    margin: 14px 0 20px;
}
.gags-note {
    background: var(--gags-surface-subtle);
    border: 1px solid var(--gags-border);
    border-left: 4px solid var(--gags-accent);
    border-radius: var(--gags-radius-md);
    padding: 14px 18px;
    color: var(--gags-ink-secondary);
    font-size: 0.92rem;
    line-height: 1.58;
    margin: 12px 0 18px;
}
.gags-section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    margin: 34px 0 6px;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--gags-border);
}
.gags-section-title {
    font-size: 1.25rem !important;
    font-weight: 700 !important;
    margin: 0 !important;
}
.gags-section-kicker {
    font-size: 0.75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--gags-accent);
}

/* Status pills */
.gags-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 7px 14px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    border: 1px solid transparent;
    margin: 6px 0 14px;
}
.gags-status-pill::before {
    content: "";
    width: 7px;
    height: 7px;
    border-radius: 999px;
    background: currentColor;
}
.status-info { background: var(--gags-accent-soft); border-color: #bfdbfe; color: var(--gags-accent); }
.status-success { background: var(--gags-success-bg); border-color: var(--gags-success-border); color: var(--gags-success-ink); }
.status-warning { background: var(--gags-warning-bg); border-color: var(--gags-warning-border); color: var(--gags-warning-ink); }
.status-danger { background: var(--gags-danger-bg); border-color: var(--gags-danger-border); color: var(--gags-danger-ink); }

/* KPI metrics */
[data-testid="stMetric"] {
    background: var(--gags-surface);
    border: 1px solid var(--gags-border);
    border-radius: var(--gags-radius-md);
    padding: 18px 20px;
    box-shadow: var(--gags-shadow-xs);
}
[data-testid="stMetricLabel"] {
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--gags-ink-muted) !important;
}
[data-testid="stMetricValue"] {
    font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    font-size: 1.85rem !important;
    font-weight: 700 !important;
    color: var(--gags-ink) !important;
}

/* Tabs */
[data-baseweb="tab-list"] {
    gap: 6px;
    background: var(--gags-surface-subtle);
    padding: 6px;
    border-radius: var(--gags-radius-md);
    border: 1px solid var(--gags-border);
    flex-wrap: wrap;
}
[data-baseweb="tab"] {
    border-radius: var(--gags-radius-sm) !important;
    padding: 8px 14px !important;
    font-size: 0.86rem !important;
    font-weight: 600 !important;
    color: var(--gags-ink-secondary) !important;
    border: none !important;
}
[aria-selected="true"][data-baseweb="tab"] {
    background: var(--gags-surface) !important;
    color: var(--gags-accent) !important;
    box-shadow: var(--gags-shadow-xs);
}

/* Inputs & forms */
[data-testid="stForm"] {
    background: var(--gags-surface);
    border: 1px solid var(--gags-border);
    border-radius: var(--gags-radius-lg);
    padding: 24px 26px;
    box-shadow: var(--gags-shadow-sm);
}
.stTextInput input,
.stTextArea textarea,
[data-baseweb="select"] > div {
    border-radius: var(--gags-radius-sm) !important;
    border-color: var(--gags-border-strong) !important;
    background-color: var(--gags-surface) !important;
    font-size: 0.92rem !important;
}
.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: var(--gags-accent) !important;
    box-shadow: 0 0 0 3px rgba(15, 76, 129, 0.14) !important;
}

/* Primary & secondary buttons */
.stButton > button[kind="primary"],
.stFormSubmitButton > button[kind="primary"] {
    background: var(--gags-accent) !important;
    border: 1px solid var(--gags-accent) !important;
    border-radius: var(--gags-radius-sm) !important;
    font-weight: 600 !important;
    padding: 0.58rem 1.15rem !important;
    transition: transform 140ms ease, background-color 140ms ease, box-shadow 140ms ease;
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
    background: var(--gags-accent-hover) !important;
    transform: translateY(-1px);
    box-shadow: var(--gags-shadow-sm);
}

/* Next-step cards */
.gags-panel {
    height: 100%;
    background: var(--gags-surface);
    border: 1px solid var(--gags-border);
    border-radius: var(--gags-radius-lg);
    padding: 22px 22px 24px;
    box-shadow: var(--gags-shadow-xs);
    transition: transform 160ms ease, box-shadow 160ms ease, border-color 160ms ease;
}
.gags-panel:hover {
    transform: translateY(-2px);
    border-color: var(--gags-border-strong);
    box-shadow: var(--gags-shadow-md);
}
.gags-panel-label {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: var(--gags-accent);
    background: var(--gags-accent-soft);
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 12px;
}
.gags-panel-title {
    font-size: 1.05rem;
    font-weight: 700;
    margin-bottom: 8px;
}
.gags-panel-text {
    margin: 0;
    font-size: 0.9rem;
    line-height: 1.58;
    color: var(--gags-ink-secondary);
}

@media (max-width: 768px) {
    .block-container { padding-top: 1rem !important; }
    .gags-topbar { flex-direction: column; align-items: flex-start; }
    [data-testid="stForm"] { padding: 16px; }
}
</style>
"""


@dataclass(frozen=True)
class Actor:
    sub: str
    name: str


@dataclass(frozen=True)
class RoutingSelection:
    contributor_type: str
    submission_type: str
    innovation_domain: str
    innovation_kind: str
    ai_involvement: str
    physical_involvement: str
    health_involvement: str
    ai_required: bool
    physical_system: bool
    health_related: bool


def _inject_design_system() -> None:
    st.markdown(DESIGN_SYSTEM_CSS, unsafe_allow_html=True)


def _render_section_heading(title: str, kicker: str | None = None) -> None:
    kicker_html = f'<span class="gags-section-kicker">{kicker}</span>' if kicker else ""
    st.markdown(
        f'<div class="gags-section-head">'
        f'<h2 class="gags-section-title">{title}</h2>'
        f"{kicker_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_header() -> None:
    st.set_page_config(page_title="GAGS | Submit & Register", page_icon="📝", layout="wide")
    inject_workflow_style()
    inject_gags_white_style()
    _inject_design_system()
    render_hero(
        "Step 01 · GAGS assurance pathway",
        "Submit an idea, venture, innovation or research",
        (
            "Register it once. GAGS creates the case and first version, then the Centre team "
            "builds the scientific and governance evidence, completes AI assurance when relevant, "
            "and issues a reviewed report for the Centre and a separate brief for you."
        ),
    )
    render_flow(1)

    st.markdown(
        '<div class="gags-note"><strong>What happens after you submit:</strong> '
        "the case is registered against your verified sign-in identity. GAGS staff carry out "
        "the assessment. You can follow the case and download your shareable brief after an "
        "authorised reviewer releases it.</div>",
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        info_col, action_col = st.columns([3.2, 1.3], vertical_alignment="center")
        with info_col:
            st.markdown("#### Interested in serving as a GAGS expert reviewer?")
            st.caption(
                "University staff, researchers and qualified practitioners can apply to join the "
                "Centre's expert pool. Read the eligibility guidance, see what evidence to "
                "prepare, and submit a profile for verification."
            )
        with action_col:
            st.page_link(
                "pages/08_GAGS_Expert_Onboarding.py",
                label="Expert onboarding guide",
                icon="🧭",
            )


def _initials(name: str) -> str:
    parts = [chunk[0].upper() for chunk in name.split() if chunk]
    return "".join(parts[:2]) or "G"


def _get_authenticated_actor() -> Actor | None:
    user = getattr(st, "user", None)
    if not (user is not None and getattr(user, "is_logged_in", False)):
        st.error(
            "This page must be opened through the GAGS Home entry point, which handles "
            "global sign-in and role routing."
        )
        return None

    actor_sub = str(getattr(user, "sub", "") or "").strip()
    actor_name = str(getattr(user, "name", "") or "").strip()

    if actor_name:
        bar_left, bar_right = st.columns([4.2, 1.0], vertical_alignment="center")
        with bar_left:
            st.markdown(
                f'<div class="gags-topbar">'
                f'<div class="gags-identity">'
                f'<div class="gags-avatar">{_initials(actor_name)}</div>'
                f"<div>"
                f'<div class="gags-identity-title">Signed in as {actor_name}</div>'
                f'<div class="gags-identity-sub">Session active across GAGS pages · verified OIDC identity</div>'
                f"</div>"
                f"</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with bar_right:
            if st.button("Sign out", key="gags_intake_logout", use_container_width=True):
                st.logout()

    if not actor_sub or not actor_name:
        st.error(
            "Your OIDC profile must provide a stable subject and display name before GAGS "
            "can register a case."
        )
        return None

    return Actor(sub=actor_sub, name=actor_name)


def _default_technical_profile(domain: str) -> str:
    if domain.startswith("AI,"):
        return "AI software"
    if domain.startswith(("Hardware,", "Manufacturing,", "Energy,", "Infrastructure,")):
        return "Hardware / IoT"
    return "Conventional software"


def _render_routing_section() -> RoutingSelection:
    _render_section_heading("Route your submission", "Intake triage")
    route_left, route_right = st.columns(2, gap="large")

    with route_left:
        with st.container(border=True):
            st.markdown("**Contributor & pathway**")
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

    default_technical = _default_technical_profile(innovation_domain)
    technical_index = KINDS.index(default_technical) if default_technical in KINDS else 0
    default_ai_idx = (
        0
        if default_technical in ("AI software", "AI-enabled hardware")
        or innovation_domain.startswith("AI,")
        else 1
    )
    default_health_idx = 0 if innovation_domain.startswith("Health,") else 1

    with route_right:
        with st.container(border=True):
            st.markdown("**Assurance screening flags**")
            innovation_kind = st.selectbox(
                "Technical assessment profile",
                KINDS,
                index=technical_index,
                help="This selects technical checks; it is separate from the broader innovation domain above.",
                key="gags_intake_technical_profile",
            )
            ai_involvement = st.selectbox(
                "Does the submission use or propose AI or machine learning?",
                INVOLVEMENT_OPTIONS,
                index=default_ai_idx,
                help="If uncertain, choose the third option. GAGS will route the case through AI assurance screening.",
                key="gags_intake_ai_involvement",
            )
            physical_involvement = st.selectbox(
                "Does it include a physical product, equipment, material or operating process?",
                PHYSICAL_OPTIONS,
                help="Select ‘Not sure’ if a physical component or real-world hazard may be involved.",
                key="gags_intake_physical_involvement",
            )
            health_involvement = st.selectbox(
                "Does it affect human health, clinical care, diagnosis, treatment or health data?",
                HEALTH_OPTIONS,
                index=default_health_idx,
                key="gags_intake_health_involvement",
            )

    ai_required = (
        ai_involvement != "No"
        or innovation_kind in ("AI software", "AI-enabled hardware")
        or innovation_domain.startswith("AI,")
    )
    physical_system = physical_involvement != "No" or innovation_kind in (
        "Hardware / IoT",
        "AI-enabled hardware",
    )
    health_related = health_involvement != "No" or innovation_domain.startswith("Health,")

    if ai_required and ai_involvement == "No":
        st.warning(
            "The selected AI system type or domain triggers AI assurance. GAGS will treat this "
            "case as requiring AI screening even though you selected ‘No’."
        )
    if physical_system and physical_involvement == "No":
        st.info(
            "The selected hardware technical profile triggers physical safety questions even though "
            "you selected ‘No’."
        )
    if health_related and health_involvement == "No":
        st.warning(
            "The selected health domain triggers health-related assurance questions even though "
            "you selected ‘No’."
        )

    return RoutingSelection(
        contributor_type=contributor_type,
        submission_type=submission_type,
        innovation_domain=innovation_domain,
        innovation_kind=innovation_kind,
        ai_involvement=ai_involvement,
        physical_involvement=physical_involvement,
        health_involvement=health_involvement,
        ai_required=ai_required,
        physical_system=physical_system,
        health_related=health_related,
    )


def _build_intake_profile(routing: RoutingSelection, data: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": submission_reports.REGISTRATION_PROFILE_SCHEMA,
        "innovation_domain": routing.innovation_domain,
        "technical_profile": routing.innovation_kind,
        "technical_explanation": data["technical_explanation"],
        "ai_involvement": routing.ai_involvement,
        "ai_assurance_required": bool(routing.ai_required),
        "physical_involvement": routing.physical_involvement,
        "health_involvement": routing.health_involvement,
        "physical_system": bool(routing.physical_system),
        "health_related": bool(routing.health_related),
        "context": {
            "summary": data["summary"],
            "affiliation": data["affiliation"],
            "use_context": data["use_context"],
            "target_users": data["target_users"],
            "geography": data["geography"],
            "alternatives": data["alternatives"],
            "maturity": data["maturity"],
        },
        "evidence": {
            "available": data["evidence_available"],
            "claims_to_test": data["claims_to_test"],
            "success_metrics": data["success_metrics"],
            "summary": data["evidence_summary"],
            "limitations": data["limitations"],
            "validation_plan": data["validation_plan"],
        },
        "ai_assurance": {
            "role": data["ai_role"],
            "inputs_outputs": data["ai_inputs_outputs"],
            "evaluation": data["ai_evaluation"],
            "human_control": data["ai_human_control"],
        },
        "physical_safety": {
            "hazards": data["physical_hazards"],
            "failure_modes": data["failure_modes"],
        },
        "health_assurance": {
            "claims": data["health_claims"],
            "human_subjects": data["human_subjects"],
            "clinical_evidence": data["clinical_evidence"],
        },
        "governance": {
            "data_categories": data["data_categories"],
            "data_handling": data["data_handling"],
            "human_oversight": data["human_oversight"],
            "inclusion": data["inclusion"],
            "harm_if_failure": data["harm_if_failure"],
            "risk_mitigations": data["risk_mitigations"],
            "misuse_and_security": data["misuse_and_security"],
            "human_research": data["human_research"],
            "environmental_impact": data["environmental_impact"],
            "regulatory_status": data["regulatory_status"],
            "ethics_status": data["ethics_status"],
            "ip_status": data["ip_status"],
        },
        "humanitas": data["humanitas_answers"],
        "implementation": {
            "adoption_path": data["adoption_path"],
            "operating_requirements": data["operating_requirements"],
            "sustainability": data["sustainability"],
            "support_needed": data["support_needed"],
            "team_capability": data["team_capability"],
        },
        "gags_question": data["gags_question"],
        "submitter_attestation": data["submitter_attestation"],
    }


def _render_intake_form(actor: Actor, routing: RoutingSelection) -> None:
    _render_section_heading("GAGS registration dossier", "Structured intake")
    st.caption(
        "The dossier is structured so GAGS can set the right scientific, safety, fairness, "
        "regulatory and implementation investigations. Answer ‘Not yet known’ where needed; "
        "do not guess or claim evidence you do not have."
    )
    st.markdown(
        '<div class="gags-note"><strong>GAGS Humanitas lens:</strong> every submission is '
        "considered through the Compact’s seven principles — Human Dignity, Solidarity, "
        "Subsidiarity, the Common Good, the Universal Destination of Goods, Truth and the "
        "Integral Person. AI submissions also enter the dedicated AI assurance pathway. "
        "This registration records your perspective; it does not certify compliance or replace "
        "independent review.</div>",
        unsafe_allow_html=True,
    )

    with st.form("gags_submission_intake", clear_on_submit=False):
        tabs = st.tabs(
            (
                "1 · Purpose & context",
                "2 · Claims & evidence",
                "3 · System & AI",
                "4 · Risk & governance",
                "5 · Humanitas",
                "6 · Validation & adoption",
            )
        )
        purpose_tab, evidence_tab, technical_tab, governance_tab, humanitas_tab, delivery_tab = tabs

        with purpose_tab:
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                title = st.text_input("Name of the idea, venture, innovation or research *", max_chars=180)
                category = st.text_input(
                    "Sector or specific field *",
                    max_chars=120,
                    placeholder="For example: primary care, smallholder farming, rural power, student learning",
                )
            with c2:
                affiliation = st.text_input(
                    "Institution, organisation or community affiliation *",
                    max_chars=300,
                    placeholder="Enter ‘independent’ or ‘not yet decided’ if applicable",
                )
                geography = st.text_input(
                    "Intended location or population *",
                    max_chars=500,
                    placeholder="State, community, institution, country or ‘not yet decided’",
                )
            summary = st.text_area(
                "Describe it in plain language *",
                max_chars=1200,
                height=100,
                help="What is it, what does it do, and what makes it different?",
            )
            problem = st.text_area("Problem or research question *", max_chars=6000, height=130)
            proposal = st.text_area(
                "Proposed approach, method or operating principle *", max_chars=6000, height=130
            )
            intended_benefit = st.text_area(
                "Who may benefit, and what change do you expect? *", max_chars=4000, height=100
            )
            use_context = st.text_area(
                "Where and under what conditions will it be used? *",
                max_chars=1500,
                height=90,
                help="Describe the real setting, infrastructure, operating conditions and constraints.",
            )
            target_users = st.text_area(
                "Who will use it or be affected by it? *",
                max_chars=1500,
                height=90,
                help="Include intended users, affected communities and groups that may be excluded.",
            )
            alternatives = st.text_area(
                "What is done today, and what alternatives already exist? *", max_chars=2000, height=90
            )

        with evidence_tab:
            e1, e2 = st.columns(2, gap="medium")
            with e1:
                maturity = st.selectbox(
                    "Current development stage *", submission_reports.MATURITY_STAGES
                )
            with e2:
                evidence_available = st.multiselect(
                    "Evidence already available *",
                    submission_reports.EVIDENCE_TYPES,
                    help="Select all that apply. Select ‘None yet’ if no evidence has been generated.",
                )
            claims_to_test = st.text_area(
                "What specific claims should GAGS test? *",
                max_chars=3000,
                height=100,
                help="Write claims that could be checked, not only broad aspirations.",
            )
            success_metrics = st.text_area(
                "What measurable results would count as success? *", max_chars=2000, height=90
            )
            evidence_summary = st.text_area(
                "Summarise the evidence and where it came from *",
                max_chars=3000,
                height=110,
                help="If evidence is not yet available, say so. Later, attach source material through the evidence workflow.",
            )
            limitations = st.text_area(
                "What is not yet proven, and what limitations are already known? *",
                max_chars=2500,
                height=100,
            )
            validation_plan = st.text_area(
                "How should the key claims be validated, and by whom? *", max_chars=2500, height=100
            )

        with technical_tab:
            technical_explanation = st.text_area(
                "Describe the main components, workflow or research method *",
                max_chars=3000,
                height=110,
            )
            if routing.ai_required:
                with st.container(border=True):
                    st.markdown("**AI assurance routing**")
                    ai_role = st.selectbox("What role would AI play? *", AI_ROLES)
                    ai_inputs_outputs = st.text_area(
                        "What data goes into the AI system, and what output does it produce? *",
                        max_chars=2500,
                        height=100,
                    )
                    ai_evaluation = st.text_area(
                        "What evaluation data, testing or performance evidence exists? *",
                        max_chars=2500,
                        height=100,
                    )
                    ai_human_control = st.text_area(
                        "When can a person inspect, challenge, override or stop an AI output? *",
                        max_chars=1800,
                        height=90,
                    )
            else:
                ai_role = ai_inputs_outputs = ai_evaluation = ai_human_control = (
                    "Not applicable; AI not declared"
                )
                st.info(
                    "AI is not currently declared. GAGS may still identify an AI component during "
                    "scope confirmation and add the required AI assurance work."
                )

            if routing.physical_system:
                with st.container(border=True):
                    st.markdown("**Physical system and safety routing**")
                    physical_hazards = st.text_area(
                        "Could it injure people, damage property, affect the environment or disrupt "
                        "essential services? Describe hazards or say ‘not yet assessed’. *",
                        max_chars=2000,
                        height=90,
                    )
                    failure_modes = st.text_area(
                        "What happens if it fails, behaves unexpectedly or is used incorrectly? *",
                        max_chars=2000,
                        height=90,
                    )
            else:
                physical_hazards = failure_modes = "Not applicable; no physical system declared"

            if routing.health_related:
                with st.container(border=True):
                    st.markdown("**Health-specific routing**")
                    health_claims = st.text_area(
                        "Does it make a diagnostic, treatment, prevention or health decision claim? "
                        "State the claim or ‘none’. *",
                        max_chars=1800,
                        height=85,
                    )
                    human_subjects = st.text_area(
                        "Will it involve patients, human participants, clinical records or biological "
                        "samples? Explain or say ‘not yet known’. *",
                        max_chars=1500,
                        height=85,
                    )
                    clinical_evidence = st.text_area(
                        "What clinical, laboratory or field evidence exists, and what approvals are in place? *",
                        max_chars=2000,
                        height=90,
                    )
            else:
                health_claims = human_subjects = clinical_evidence = (
                    "Not applicable; health domain not selected"
                )

        with governance_tab:
            data_categories = st.text_area(
                "What data, materials or resources does it use? Note personal, sensitive, child, "
                "health, financial, biometric or location data. *",
                max_chars=2000,
                height=100,
                help="Do not enter actual personal records, patient details, passwords or confidential data.",
            )
            data_handling = st.text_area(
                "How are data, access, consent, retention and security handled? *",
                max_chars=2000,
                height=100,
                help="If these arrangements have not been designed, state that clearly.",
            )
            human_oversight = st.text_area(
                "Who remains accountable, and what meaningful human oversight is provided? *",
                max_chars=1800,
                height=90,
            )
            inclusion = st.text_area(
                "How could access, performance or harm differ across gender, disability, age, "
                "language, income or location? *",
                max_chars=1800,
                height=90,
            )
            harm_if_failure = st.text_area(
                "What is the most serious credible consequence of failure or misuse? *",
                max_chars=1800,
                height=90,
            )
            risk_mitigations = st.text_area(
                "What safeguards, incident response or redress are planned? *",
                max_chars=2000,
                height=100,
            )
            misuse_and_security = st.text_area(
                "How could it be misused or attacked, and what security controls or response are planned? *",
                max_chars=2000,
                height=95,
            )
            human_research = st.text_area(
                "Does it involve people, identifiable information, animals or biological materials? "
                "Describe consent and approvals, or say ‘none / not yet assessed’. *",
                max_chars=1800,
                height=90,
            )
            environmental_impact = st.text_area(
                "Could it affect the environment, natural resources or essential infrastructure? "
                "Describe likely effects or say ‘not yet assessed’. *",
                max_chars=1500,
                height=85,
            )
            regulatory_status = st.text_area(
                "Relevant laws, standards, licences or regulatory approvals; state status or ‘not yet assessed’. *",
                max_chars=2000,
                height=90,
            )
            ethics_status = st.text_area(
                "Ethics review, community consultation, consent or institutional approval; state "
                "status or ‘not applicable / not yet assessed’. *",
                max_chars=1800,
                height=90,
            )
            ip_status = st.text_area(
                "Who owns or may own the intellectual property, and are there third-party dependencies? *",
                max_chars=1500,
                height=85,
            )

        with humanitas_tab:
            st.markdown("#### Reflect on the people and communities affected")
            st.caption(
                "These questions follow the seven Humanitas AI Compact principles. Describe the "
                "actual people, power relationships and local context involved; if the answer is "
                "not yet known, say so and GAGS will treat it as an evidence gap."
            )
            humanitas_answers = {}
            for principle in submission_reports.HUMANITAS_PRINCIPLES:
                with st.container(border=True):
                    st.markdown(f"**{principle['label']}**")
                    st.caption(principle["prompt"])
                    humanitas_answers[principle["key"]] = st.text_area(
                        "Your reflection *",
                        max_chars=2000,
                        height=95,
                        key=f"gags_humanitas_{principle['key']}",
                    )

        with delivery_tab:
            adoption_path = st.text_area(
                "How could it be adopted, delivered or commercialised? Who decides and who pays? *",
                max_chars=2200,
                height=95,
            )
            operating_requirements = st.text_area(
                "What equipment, skills, infrastructure, data, partners or approvals are needed to operate it? *",
                max_chars=2000,
                height=90,
            )
            sustainability = st.text_area(
                "What are the main costs and how could operation be sustained over time? *",
                max_chars=1800,
                height=90,
            )
            support_needed = st.text_area(
                "What support do you need from the Centre? *",
                max_chars=1500,
                height=85,
                help="Examples: scientific validation, prototype facilities, regulatory advice, IP support, mentors, user testing or industry access.",
            )
            team_capability = st.text_area(
                "What skills or partners are already available, and what capability is missing? *",
                max_chars=1500,
                height=85,
            )
            gags_question = st.text_area(
                "What is the most important question you want GAGS to answer? *",
                max_chars=1200,
                height=80,
            )

        st.divider()
        st.caption(
            "Registration is a claim record, not proof of performance or approval. GAGS will "
            "preserve what you declared, identify evidence gaps and set the assessment pathway. "
            "Do not submit personal data or confidential source files in these text fields."
        )
        submitter_attestation = st.checkbox(
            "I confirm that I am authorised to submit this material, that my answers are accurate "
            "to the best of my knowledge, and that I have not entered another person's sensitive "
            "personal information."
        )
        submit = st.form_submit_button(
            "Register the structured submission with GAGS",
            type="primary",
            use_container_width=True,
        )

    if not submit:
        return

    form_data = {
        "technical_explanation": technical_explanation,
        "summary": summary,
        "affiliation": affiliation,
        "use_context": use_context,
        "target_users": target_users,
        "geography": geography,
        "alternatives": alternatives,
        "maturity": maturity,
        "evidence_available": evidence_available,
        "claims_to_test": claims_to_test,
        "success_metrics": success_metrics,
        "evidence_summary": evidence_summary,
        "limitations": limitations,
        "validation_plan": validation_plan,
        "ai_role": ai_role,
        "ai_inputs_outputs": ai_inputs_outputs,
        "ai_evaluation": ai_evaluation,
        "ai_human_control": ai_human_control,
        "physical_hazards": physical_hazards,
        "failure_modes": failure_modes,
        "health_claims": health_claims,
        "human_subjects": human_subjects,
        "clinical_evidence": clinical_evidence,
        "data_categories": data_categories,
        "data_handling": data_handling,
        "human_oversight": human_oversight,
        "inclusion": inclusion,
        "harm_if_failure": harm_if_failure,
        "risk_mitigations": risk_mitigations,
        "misuse_and_security": misuse_and_security,
        "human_research": human_research,
        "environmental_impact": environmental_impact,
        "regulatory_status": regulatory_status,
        "ethics_status": ethics_status,
        "ip_status": ip_status,
        "humanitas_answers": humanitas_answers,
        "adoption_path": adoption_path,
        "operating_requirements": operating_requirements,
        "sustainability": sustainability,
        "support_needed": support_needed,
        "team_capability": team_capability,
        "gags_question": gags_question,
        "submitter_attestation": submitter_attestation,
    }

    try:
        intake_profile = _build_intake_profile(routing, form_data)
        submission_reports.validate_registration_profile(intake_profile)
        receipt = submission_reports.create_intake_case(
            database_path(),
            actor_sub=actor.sub,
            actor_name=actor.name,
            submission_type=routing.submission_type,
            title=title,
            problem=problem,
            proposal=proposal,
            intended_benefit=intended_benefit,
            innovation_kind=routing.innovation_kind,
            declared_ai=routing.ai_required,
            category=category,
            contributor_type=routing.contributor_type,
            innovation_domain=routing.innovation_domain,
            intake_profile=intake_profile,
        )
        project_id = receipt["project_id"]
        st.session_state["gags_selected_project"] = project_id
        st.session_state["gateway_project"] = project_id
        st.session_state["studio_project"] = project_id
        st.session_state[f"gateway_version_{project_id}"] = receipt["version_id"]
        st.session_state["gags_intake_receipt"] = receipt["case_id"]
        st.session_state["gags_intake_armed"] = False
        st.rerun()
    except (ValueError, PermissionError, OSError, sqlite3.Error) as exc:
        st.error(f"GAGS could not register this submission: {exc}")


def _render_dashboard(actor: Actor | None) -> None:
    _render_section_heading("My GAGS dashboard", "Submissions")
    st.caption(
        "Only submissions registered under your signed-in identity appear here. Internal "
        "assessment notes and other people’s cases are not shown."
    )
    if actor is None:
        return

    db_path = database_path()
    try:
        my_cases = submission_reports.list_my_cases(db_path, actor.sub)
    except (ValueError, PermissionError, OSError, sqlite3.Error) as exc:
        st.error(f"GAGS could not load your submissions: {exc}")
        return

    released_count = 0
    for own_case in my_cases:
        try:
            released_count += bool(
                submission_reports.list_reports(db_path, own_case["case_id"], actor_sub=actor.sub)
            )
        except (ValueError, PermissionError):
            continue

    metric_cols = st.columns(3, gap="medium")
    metric_cols[0].metric("Your submissions", len(my_cases))
    metric_cols[1].metric("AI assurance cases", sum(bool(row["declared_ai"]) for row in my_cases))
    metric_cols[2].metric("Reports released", released_count)

    if not my_cases:
        st.info("You have not registered a GAGS submission under this account yet.")
        return

    case_labels = {
        row["case_id"]: (
            f"{row['title']} · {row['case_id']} · {row['status'].replace('_', ' ').title()}"
        )
        for row in my_cases
    }
    selected_case_id = st.selectbox(
        "Your cases",
        list(case_labels),
        format_func=case_labels.get,
        key="submitter_dashboard_case",
    )
    selected_case = next(row for row in my_cases if row["case_id"] == selected_case_id)

    with st.container(border=True):
        st.markdown(f"### {selected_case['title']}")
        pathway_label = submission_reports.SUBMISSION_TYPE_LABELS.get(
            selected_case["submission_type"],
            selected_case["submission_type"].replace("_", " ").title(),
        )
        st.caption(
            f"{pathway_label} · {selected_case.get('innovation_domain', 'Domain not recorded')} · "
            f"submitted {selected_case['created_at'][:10]} · case {selected_case['case_id']}"
        )
        status_text, status_cls = STATUS_LABELS.get(
            selected_case["status"],
            (selected_case["status"].replace("_", " ").title(), "status-info"),
        )
        st.markdown(
            f'<div class="gags-status-pill {status_cls}">{status_text}</div>',
            unsafe_allow_html=True,
        )

        with st.expander("Your submission details", expanded=False):
            st.markdown("**Plain-language summary**")
            try:
                registration = json.loads(selected_case.get("intake_profile_json") or "{}")
                st.write(registration.get("context", {}).get("summary", "Not recorded"))
            except (TypeError, ValueError):
                registration = {}
                st.error(
                    "GAGS could not read the saved registration dossier. Contact the Centre before "
                    "relying on it."
                )

            st.markdown("**Problem or research question**")
            st.write(selected_case["problem"])
            st.markdown("**Proposed approach**")
            st.write(selected_case["proposal"])
            st.markdown("**Intended benefit**")
            st.write(selected_case["intended_benefit"])
            st.markdown("**Structured GAGS registration answers**")
            if registration:
                render_registration_answers(st, registration)

        reports = submission_reports.list_reports(db_path, selected_case_id, actor_sub=actor.sub)
        if not reports:
            st.caption(
                "Your shareable report will appear here after assessment, independent review and "
                "authorised release."
            )
            return

        report = reports[0]
        if report["integrity"] == "verified":
            st.success("Your shareable GAGS report is ready.")
            st.download_button(
                "Download your GAGS report",
                report["markdown"],
                file_name=f"{selected_case_id}_submitter_report.md",
                mime="text/markdown",
                key=f"submitter_report_{selected_case_id}",
            )
            with st.expander("Preview report"):
                st.markdown(report["markdown"])
        else:
            st.error(
                "GAGS detected an integrity problem in the released report. Contact the Centre "
                "before relying on it."
            )


def _render_next_steps() -> None:
    _render_section_heading("What the Centre will do", "Pathway")
    cols = st.columns(3, gap="medium")
    for column, (label, title, detail) in zip(cols, NEXT_STEPS):
        with column:
            st.markdown(
                f'<div class="gags-panel"><div class="gags-panel-label">{label}</div>'
                f'<div class="gags-panel-title">{title}</div>'
                f'<p class="gags-panel-text">{detail}</p></div>',
                unsafe_allow_html=True,
            )


def main() -> None:
    _render_header()
    actor = _get_authenticated_actor()

    if actor is not None:
        if not st.session_state.get("gags_intake_armed", False):
            with st.container(border=True):
                left, right = st.columns([3.5, 1.3], vertical_alignment="center")
                with left:
                    st.markdown("**Ready to register a case?**")
                    st.caption(
                        "Your sign-in is active. GAGS opens the form only when you choose to start "
                        "a submission. Your identity provider may reuse its browser session instead "
                        "of asking you to verify again."
                    )
                with right:
                    if st.button(
                        f"Start submission as {actor.name}",
                        type="primary",
                        key="gags_intake_start",
                        use_container_width=True,
                    ):
                        st.session_state["gags_intake_armed"] = True
                        st.rerun()
        else:
            routing = _render_routing_section()
            _render_intake_form(actor, routing)

    receipt_id = st.session_state.pop("gags_intake_receipt", None)
    if receipt_id:
        st.success(f"GAGS submission registered successfully. Your case ID is {receipt_id}.")

    _render_dashboard(actor)
    _render_next_steps()


main()
