"""Professional entry page for the GAGS scientific assurance pathway."""
from __future__ import annotations

import streamlit as st

from gags_platform.flow_ui import inject_gags_white_style, inject_workflow_style, render_flow, render_hero


st.set_page_config(page_title="GAGS · Global AI Governance Framework", page_icon="⚖️", layout="wide")
inject_workflow_style()
inject_gags_white_style()
render_hero(
    "Global AI Governance Framework · Veritas University",
    "A clear route from innovation to evidence",
    "GAGS helps the Centre examine an idea, research output, venture or innovation through scientific investigation and proportionate AI assurance—then records what the evidence supports and what still needs work.",
)
render_flow(0)

start, overview = st.columns([1.2, 1], gap="large")
with start:
    st.markdown('<div class="gags-panel"><div class="gags-panel-label">Start here</div><div class="gags-panel-title">Register an innovation for GAGS assessment</div><p class="gags-panel-text">One submission creates the case, its first version and a private submitter record. The assessment team then builds the evidence with the submitter.</p></div>', unsafe_allow_html=True)
    st.page_link("pages/00_GAGS_Workspace.py", label="Start a GAGS submission", icon="📝", use_container_width=True)
with overview:
    st.markdown('<div class="gags-panel"><div class="gags-panel-label">What the process produces</div><div class="gags-panel-title">Two reports, one evidence record</div><p class="gags-panel-text">The Centre receives a detailed assurance dossier. The individual receives a separate, shareable brief with the findings, decision and next steps. Internal reviewer notes stay in the Centre dossier.</p></div>', unsafe_allow_html=True)

st.markdown('<div class="gags-section-title">What GAGS examines</div>', unsafe_allow_html=True)
columns = st.columns(4, gap="medium")
assurance_areas = (
    ("Scientific basis", "Claims, methods, assumptions and supporting evidence."),
    ("AI assurance", "Model purpose, evaluation, limitations and human oversight when AI is involved."),
    ("People and society", "Human dignity, safety, fairness, inclusion and wider effects."),
    ("Governance record", "Versioned evidence, independent review, reasons and an auditable decision."),
)
for column, (title, detail) in zip(columns, assurance_areas):
    with column:
        st.markdown(f'<div class="gags-panel"><div class="gags-panel-title">{title}</div><p class="gags-panel-text">{detail}</p></div>', unsafe_allow_html=True)

st.markdown('<div class="gags-note"><strong>Assurance boundary:</strong> a GAGS assessment supports a responsible next decision. It is not regulatory certification, clinical clearance, investment approval or permission to deploy.</div>', unsafe_allow_html=True)

with st.expander("Explore GAGS research laboratories"):
    st.write("The domain laboratories support specialised GAGS research. They are separate from the four-step submission and assurance pathway.")
    lab_a, lab_b, lab_c = st.columns(3)
    lab_a.page_link("pages/02_Healthcare_Equity.py", label="Healthcare Equity")
    lab_b.page_link("pages/3_Sustainable_Agrotech.py", label="Sustainable Agrotech")
    lab_c.page_link("pages/Education_equity.py", label="Education Equity")
    lab_d, lab_e, lab_f = st.columns(3)
    lab_d.page_link("pages/Financial_Inclusion.py", label="Financial Inclusion")
    lab_e.page_link("pages/2_National_Security.py", label="National Security")
    lab_f.page_link("pages/judicial_system.py", label="Judicial Systems")
