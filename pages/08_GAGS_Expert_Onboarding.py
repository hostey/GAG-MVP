"""Signed-in, self-service application to join the GAGS expert pool."""

import base64
from datetime import datetime
import html
import mimetypes
from pathlib import Path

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

# ══════════════════════════════════════════════════════════════════════════════
# PAGE-SCOPED VISUAL LAYER — white editorial surface, centred measure.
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
#
# Layout rules applied here:
#   • Content is centred at a readable measure (max 860px).
#   • The banner image is rendered ONCE through Streamlit, inside a styled
#     frame, with a fixed aspect ratio and object-fit: cover.
#   • No negative margins; the title block flows under the image naturally.
#   • Forms use hairline cards; primary CTA uses the teal→indigo gradient.
#   • Visible focus rings on every interactive surface (WCAG 2.2 AA 2.4.11).
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <style>
        :root {
            --e-ink:        #0B1220;
            --e-slate:      #334155;
            --e-muted:      #64748B;
            --e-hairline:   #E2E8F0;
            --e-hairline-2: #CBD5E1;
            --e-paper:      #FFFFFF;
            --e-mist:       #F8FAFC;
            --e-teal:       #0D9488;
            --e-teal-soft:  #14B8A6;
            --e-indigo:     #6366F1;
            --e-emerald:    #059669;
            --e-amber:      #F59E0B;
            --e-rose:       #E11D48;
        }

        /* ── White canvas, centred measure ─────────────────────────────── */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"] {
            background-color: var(--e-paper) !important;
            color: var(--e-ink) !important;
        }
        [data-testid="stHeader"] {
            border-bottom: 1px solid var(--e-hairline);
            backdrop-filter: blur(8px);
            background: rgba(255,255,255,.85) !important;
        }
        [data-testid="stMainBlockContainer"] {
            max-width: 860px !important;
            margin: 0 auto !important;
            padding: 2.25rem 1.5rem 5rem 1.5rem !important;
        }

        /* ── Banner: one image, one frame, one overlay ─────────────────── */
        .e-banner {
            position: relative;
            border-radius: 18px;
            overflow: hidden;
            border: 1px solid var(--e-hairline);
            background: #0F172A;
            box-shadow: 0 20px 40px -28px rgba(15, 23, 42, .55);
            margin: 0 0 1.5rem 0;
        }
        .e-banner img {
            width: 100%;
            height: 100%;
            object-fit: cover;
            object-position: center 25%;
            display: block;
        }
        .e-banner .e-banner-media {
            position: relative;
            aspect-ratio: 16 / 7;
            max-height: 380px;
            overflow: hidden;
        }
        .e-banner .e-banner-scrim {
            position: absolute;
            inset: 0;
            background: linear-gradient(
                180deg,
                rgba(15, 23, 42, 0.06) 0%,
                rgba(15, 23, 42, 0.42) 55%,
                rgba(15, 23, 42, 0.90) 100%
            );
            pointer-events: none;
        }
        .e-banner .e-banner-body {
            position: absolute;
            left: 0;
            right: 0;
            bottom: 0;
            padding: 0 1.75rem 1.5rem 1.75rem;
            color: #FFFFFF;
            z-index: 2;
        }
        .e-banner .e-kicker {
            display: inline-block;
            font-size: .68rem;
            font-weight: 700;
            letter-spacing: .1em;
            text-transform: uppercase;
            color: #E2E8F0;
            background: rgba(15, 23, 42, .72);
            border: 1px solid rgba(255, 255, 255, .22);
            border-radius: 999px;
            padding: .28rem .72rem;
            margin-bottom: .55rem;
        }
        .e-banner .e-banner-title {
            font-size: 1.35rem;
            font-weight: 800;
            letter-spacing: -.02em;
            line-height: 1.22;
            margin: 0 0 .35rem 0;
        }
        .e-banner .e-banner-sub {
            font-size: .92rem;
            line-height: 1.55;
            color: #E2E8F0;
            margin: 0;
            max-width: 62ch;
        }

        /* ── Section headers ──────────────────────────────────────────── */
        .e-eyebrow {
            font-size: .68rem;
            font-weight: 700;
            letter-spacing: .14em;
            text-transform: uppercase;
            color: var(--e-teal);
            margin: 2rem 0 .35rem 0;
        }
        .e-title {
            font-size: 1.32rem;
            font-weight: 800;
            letter-spacing: -.02em;
            color: var(--e-ink);
            margin: 0 0 .5rem 0;
            line-height: 1.25;
        }
        .e-lead {
            font-size: .93rem;
            line-height: 1.6;
            color: var(--e-slate);
            margin: 0 0 1.15rem 0;
            max-width: 70ch;
        }

        /* ── Identity bar ─────────────────────────────────────────────── */
        .e-identity {
            display: flex;
            flex-wrap: wrap;
            gap: .5rem 1.5rem;
            align-items: center;
            background: var(--e-mist);
            border: 1px solid var(--e-hairline);
            border-radius: 12px;
            padding: .8rem 1.1rem;
            margin: .75rem 0 1.25rem 0;
            font-size: .86rem;
            color: var(--e-slate);
        }
        .e-identity strong { color: var(--e-ink); }

        /* ── Steps grid ───────────────────────────────────────────────── */
        .e-steps {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: .75rem;
            margin: .75rem 0 1.25rem 0;
        }
        .e-step {
            background: var(--e-paper);
            border: 1px solid var(--e-hairline);
            border-radius: 12px;
            padding: .95rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, .04);
            transition: border-color .15s ease, box-shadow .15s ease, transform .15s ease;
        }
        .e-step:hover {
            border-color: rgba(13, 148, 136, .35);
            box-shadow: 0 10px 22px -18px rgba(13, 148, 136, .55);
            transform: translateY(-1px);
        }
        .e-step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 24px;
            height: 24px;
            border-radius: 999px;
            background: linear-gradient(135deg, var(--e-teal), var(--e-indigo));
            color: #FFFFFF;
            font-size: .74rem;
            font-weight: 800;
            margin-bottom: .55rem;
        }
        .e-step-title {
            font-size: .86rem;
            font-weight: 700;
            color: var(--e-ink);
            margin-bottom: .22rem;
            letter-spacing: -.005em;
        }
        .e-step-copy {
            font-size: .78rem;
            line-height: 1.5;
            color: var(--e-muted);
        }

        /* ── Status banner ────────────────────────────────────────────── */
        .e-status {
            position: relative;
            background: var(--e-mist);
            border: 1px solid var(--e-hairline);
            border-left: 4px solid var(--e-teal);
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin: 1.25rem 0;
        }
        .e-status .e-status-label {
            font-size: .68rem;
            text-transform: uppercase;
            letter-spacing: .1em;
            color: var(--e-muted);
            font-weight: 700;
        }
        .e-status .e-status-value {
            font-size: 1.05rem;
            font-weight: 800;
            color: var(--e-ink);
            margin-top: .15rem;
            letter-spacing: -.01em;
        }
        .e-status .e-status-note {
            margin-top: .6rem;
            color: var(--e-slate);
            font-size: .88rem;
        }

        /* ── Streamlit container cards ────────────────────────────────── */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--e-paper) !important;
            border-color: var(--e-hairline) !important;
            border-radius: 14px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, .04) !important;
        }

        /* ── Inputs ───────────────────────────────────────────────────── */
        .stTextInput input,
        .stTextArea textarea,
        .stNumberInput input,
        [data-baseweb="select"] > div {
            background-color: var(--e-paper) !important;
            border-color: var(--e-hairline-2) !important;
            border-radius: 10px !important;
            color: var(--e-ink) !important;
            transition: border-color .15s ease, box-shadow .15s ease;
        }
        .stTextInput input:focus,
        .stTextArea textarea:focus,
        .stNumberInput input:focus,
        [data-baseweb="select"] > div:focus-within {
            border-color: var(--e-teal-soft) !important;
            box-shadow: 0 0 0 3px rgba(20, 184, 166, .18) !important;
        }

        /* ── Buttons ──────────────────────────────────────────────────── */
        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, var(--e-teal) 0%, #0F766E 60%, var(--e-indigo) 120%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            padding: .65rem 1.35rem !important;
            font-weight: 700 !important;
            letter-spacing: .01em;
            width: 100%;
            box-shadow: 0 10px 24px -16px rgba(13, 148, 136, .65);
            transition: transform .12s ease, box-shadow .12s ease, filter .12s ease;
        }
        .stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            filter: brightness(1.04);
            box-shadow: 0 14px 28px -16px rgba(13, 148, 136, .75);
        }
        .stButton > button:not([kind="primary"]) {
            background-color: var(--e-paper) !important;
            color: var(--e-ink) !important;
            border: 1px solid var(--e-hairline-2) !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            transition: background .15s ease, border-color .15s ease;
        }
        .stButton > button:not([kind="primary"]):hover {
            background-color: var(--e-mist) !important;
            border-color: var(--e-teal-soft) !important;
        }
        .stButton > button:focus-visible {
            outline: 2px solid var(--e-teal-soft) !important;
            outline-offset: 2px !important;
        }

        /* ── Expanders ────────────────────────────────────────────────── */
        [data-testid="stExpander"] {
            border: 1px solid var(--e-hairline) !important;
            border-radius: 12px !important;
            background: var(--e-paper);
            overflow: hidden;
            transition: border-color .15s ease, box-shadow .15s ease;
        }
        [data-testid="stExpander"]:hover {
            border-color: rgba(13, 148, 136, .32) !important;
            box-shadow: 0 8px 20px -16px rgba(13, 148, 136, .45);
        }
        [data-testid="stExpander"] details > summary {
            font-weight: 600;
            color: var(--e-ink);
        }

        /* ── Alerts ───────────────────────────────────────────────────── */
        [data-testid="stAlert"] {
            border-radius: 12px;
            border: 1px solid var(--e-hairline);
            background: var(--e-paper);
            box-shadow: 0 1px 0 rgba(15, 23, 42, .02);
        }
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
            font-weight: 600;
            letter-spacing: -.003em;
        }

        hr {
            border-color: var(--e-hairline) !important;
            margin: 1.75rem 0 !important;
        }

        /* ── Responsive ───────────────────────────────────────────────── */
        @media (max-width: 720px) {
            [data-testid="stMainBlockContainer"] {
                padding: 1.5rem 1rem 4rem 1rem !important;
            }
            .e-banner .e-banner-media { aspect-ratio: 16 / 10; }
            .e-banner .e-banner-body { padding: 0 1rem 1rem 1rem; }
            .e-banner .e-banner-title { font-size: 1.1rem; }
            .e-banner .e-banner-sub { font-size: .84rem; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════════
# BANNER — rendered ONCE, inside a single styled frame.
# ══════════════════════════════════════════════════════════════════════════════
BANNER_PATH = Path(__file__).resolve().parent.parent / "assets" / "Ideas Become Enterprises in the Innovation Lab.png"
banner_img_html = ""
if BANNER_PATH.exists():
    mime = mimetypes.guess_type(BANNER_PATH.name)[0] or "image/png"
    encoded = base64.b64encode(BANNER_PATH.read_bytes()).decode("ascii")
    banner_img_html = f'<img src="data:{mime};base64,{encoded}" alt="GAGS innovation lab banner" />'

st.markdown(
    f"""
    <div class="e-banner">
        <div class="e-banner-media">
            {banner_img_html}
            <div class="e-banner-scrim"></div>
        </div>
        <div class="e-banner-body">
            <div class="e-kicker">GAGS Expert Pool · Independent Assurance</div>
            <div class="e-banner-title">Multidisciplinary review grounded in evidence</div>
            <p class="e-banner-sub">
                Researchers, domain specialists, and community-informed practitioners partnering
                with the Centre to verify claims, surface risks, and uphold public accountability.
            </p>
        </div>
    </div>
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
    <div class="e-identity">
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

# ── Onboarding guide ────────────────────────────────────────────────────────
st.markdown('<div class="e-eyebrow">Process</div>', unsafe_allow_html=True)
st.markdown('<div class="e-title">How to apply</div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="e-steps">
        <div class="e-step">
            <div class="e-step-num" aria-hidden="true">1</div>
            <div class="e-step-title">Check your fit</div>
            <div class="e-step-copy">Relevant training or practical experience supported by verifiable references.</div>
        </div>
        <div class="e-step">
            <div class="e-step-num" aria-hidden="true">2</div>
            <div class="e-step-title">Prepare evidence</div>
            <div class="e-step-copy">DOIs, public profiles, credentials, patents, or technical reports.</div>
        </div>
        <div class="e-step">
            <div class="e-step-num" aria-hidden="true">3</div>
            <div class="e-step-title">Complete profile</div>
            <div class="e-step-copy">Select domain, specialties, availability, and conflict disclosures.</div>
        </div>
        <div class="e-step">
            <div class="e-step-num" aria-hidden="true">4</div>
            <div class="e-step-title">Centre review</div>
            <div class="e-step-copy">Administrators verify evidence; submitting does not grant case access.</div>
        </div>
        <div class="e-step">
            <div class="e-step-num" aria-hidden="true">5</div>
            <div class="e-step-title">Assignment</div>
            <div class="e-step-copy">Separate Case or Venture Reviewer appointment unlocks assigned work.</div>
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
        f"<div class='e-status-note'><strong>Centre note:</strong> "
        f"{html.escape(str(profile['application_note']))}</div>"
        if profile.get("application_note")
        else ""
    )
    st.markdown(
        f"""
        <div class="e-status">
            <div class="e-status-label">Application status</div>
            <div class="e-status-value">{html.escape(status_text)}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
    if raw_status == "pending":
        st.info("Your application has already been received and is awaiting Centre verification. Please do not submit it again. The Centre will update this page if more information is needed.")
        st.stop()
    if raw_status == "changes_requested":
        st.warning("The Centre has requested changes. Update the existing application below and submit once; GAGS will update the same application record.")
    elif raw_status == "declined":
        st.info("The Centre has completed its decision on this application. Contact the Centre administrator if you need clarification.")
        st.stop()
    else:
        st.caption(
            "Approval registers your expertise. A Centre administrator must separately assign a "
            "venture or individual GAGS case."
        )
    if raw_status in ("approved", "suspended"):
        st.stop()

st.divider()

# ── Profile & evidence ──────────────────────────────────────────────────────
st.markdown('<div class="e-eyebrow">Verification</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="e-title">Expert profile and evidence for verification</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="e-lead">Provide references the Centre can verify—such as '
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