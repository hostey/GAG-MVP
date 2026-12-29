"""Professional entry page for the GAGS scientific assurance pathway."""
from __future__ import annotations

import streamlit as st

from gags_platform.flow_ui import inject_gags_white_style, inject_workflow_style, render_flow, render_hero
from gags_platform.intelligence_feed import render_intelligence_rail


st.set_page_config(page_title="GAGS · Global AI Governance Framework", page_icon="⚖️", layout="wide")
inject_workflow_style()
inject_gags_white_style()
# The native Streamlit navigation is the left pane. Keep all Home content in
# the centre pane and the live intelligence rail in the right pane.
main, intelligence = st.columns([2.15, 1], gap="large", vertical_alignment="top")

with main:
    render_hero(
        "Global AI Governance Framework · Veritas University",
        "A clear route from innovation to evidence",
        "GAGS helps the Centre examine an idea, research output, venture or innovation through scientific investigation and proportionate AI assurance—then records what the evidence supports and what still needs work.",
    )
    render_flow(0)
    allowed_paths = set(st.session_state.get("gags_allowed_page_paths", ()))
    start, overview = st.columns([1.05, 1], gap="large")
    with start:
        st.markdown('<div class="gags-panel"><div class="gags-panel-label">Start here</div><div class="gags-panel-title">Register an innovation for GAGS assessment</div><p class="gags-panel-text">One submission creates the case, its first version and a private submitter record. The assessment team then builds the evidence with the submitter.</p></div>', unsafe_allow_html=True)
        if "pages/00_GAGS_Workspace.py" in allowed_paths:
            st.page_link("pages/00_GAGS_Workspace.py", label="Open your GAGS workspace", icon="📝", use_container_width=True)
        elif "pages/06_GAGS_Review_Reports.py" in allowed_paths:
            st.page_link("pages/06_GAGS_Review_Reports.py", label="Open assigned GAGS reviews", icon="🔎", use_container_width=True)
        else:
            st.caption("Use the role-specific options in the sidebar to continue your GAGS work.")
    with overview:
        st.markdown('<div class="gags-panel"><div class="gags-panel-label">What the process produces</div><div class="gags-panel-title">Two reports, one evidence record</div><p class="gags-panel-text">The Centre receives a detailed assurance dossier. The individual receives a separate, shareable brief with the findings, decision and next steps. Internal reviewer notes stay in the Centre dossier.</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="gags-section-title">What GAGS examines</div>', unsafe_allow_html=True)
    columns = st.columns(2, gap="medium")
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

    lab_pages = (
        ("pages/02_Healthcare_Equity.py", "Healthcare Equity", "🏥", "Examine healthcare AI claims, subgroup outcomes and access constraints. This research space supports clinical AI assurance work; it does not provide clinical clearance."),
        ("pages/Education_equity.py", "Education Equity", "🎓", "Study educational AI predictions and decisions for performance gaps, fairness, opportunity and effects on students."),
        ("pages/Financial_Inclusion.py", "Financial Inclusion", "💳", "Compare model performance with approval and error patterns across customer groups, with attention to access and inclusion."),
        ("pages/3_Sustainable_Agrotech.py", "Sustainable Agrotech", "🌱", "Explore agricultural AI performance and fairness across farmer groups and operating contexts."),
        ("pages/2_National_Security.py", "National Security", "🛡️", "Investigate detection performance, false alarms, fairness and security–liberty trade-offs in security systems."),
        ("pages/judicial_system.py", "Judicial Systems", "⚖️", "Examine justice decision-support systems through error patterns, fairness, human oversight and rights impacts."),
    )
    visible_labs = [item for item in lab_pages if item[0] in allowed_paths]
    if visible_labs:
        st.markdown('<div class="gags-section-title">GAGS research laboratories</div>', unsafe_allow_html=True)
        st.markdown(
            '<p class="gags-muted">Domain workbenches for specialised GAGS research. Start and track an innovation through the four-step assurance pathway; use a laboratory when the case needs deeper domain analysis.</p>',
            unsafe_allow_html=True,
        )
        for offset in range(0, len(visible_labs), 2):
            lab_columns = st.columns(2, gap="medium")
            for column, (path, title, icon, detail) in zip(lab_columns, visible_labs[offset:offset + 2]):
                with column:
                    with st.container(border=True):
                        st.markdown(f"### {icon} {title}")
                        st.write(detail)
                        st.page_link(path, label=f"Open {title} laboratory", icon="↗", use_container_width=True)

with intelligence:
    render_intelligence_rail()

