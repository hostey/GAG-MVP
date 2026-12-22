"""Human-readable rendering helpers for structured GAGS intake dossiers."""
from __future__ import annotations

import re


SECTION_LABELS = {
    "context": "Context and intended users",
    "evidence": "Existing evidence and validation plan",
    "governance": "Governance, safeguards and impact",
    "implementation": "Implementation and sustainability",
    "ai_assurance": "AI system details",
    "physical_safety": "Physical safety",
    "health_assurance": "Health and clinical assurance",
    "humanitas": "Humanitas principles",
}
FIELD_LABELS = {
    "innovation_domain": "Primary innovation domain",
    "technical_profile": "Technical assessment profile",
    "technical_explanation": "Technical explanation",
    "ai_involvement": "AI involvement",
    "physical_involvement": "Physical system involvement",
    "health_involvement": "Health involvement",
    "ai_assurance_required": "AI assurance required",
    "physical_system": "Physical system present",
    "health_related": "Health-related impact",
    "gags_question": "GAGS assessment question",
    "inputs_outputs": "System inputs and outputs",
    "human_control": "Human oversight and control",
    "ip_status": "Intellectual property status",
    "data_categories": "Data categories",
    "human_subjects": "Human participants",
}


def _label(value):
    if value in FIELD_LABELS:
        return FIELD_LABELS[value]
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(value or ""))
    text = text.replace("_", " ").strip().title()
    return text.replace("Ai ", "AI ").replace(" Ip ", " IP ").replace("Url", "URL")


def _render_value(st, label, value, depth=0):
    st.markdown(f"**{_label(label)}**")
    if isinstance(value, dict):
        for key, item in value.items():
            _render_value(st, key, item, depth + 1)
    elif isinstance(value, list):
        if not value:
            st.caption("Not recorded")
        else:
            for item in value:
                if isinstance(item, dict):
                    with st.container(border=True):
                        for key, nested in item.items():
                            _render_value(st, key, nested, depth + 1)
                elif isinstance(item, list):
                    _render_value(st, label, item, depth + 1)
                else:
                    st.markdown("- " + str(item))
    elif isinstance(value, bool):
        st.write("Yes" if value else "No")
    elif value is None or (isinstance(value, str) and not value.strip()):
        st.caption("Not recorded")
    else:
        st.write(value)


def render_registration_answers(st, profile):
    """Render stored intake answers as labelled sections, never raw JSON."""
    if not isinstance(profile, dict) or not profile:
        st.caption("No structured registration answers were saved.")
        return

    routing_keys = (
        "innovation_domain", "technical_profile", "technical_explanation",
        "ai_involvement", "physical_involvement", "health_involvement",
        "ai_assurance_required", "physical_system", "health_related", "gags_question",
    )
    routing = [(key, profile[key]) for key in routing_keys if key in profile]
    if routing:
        st.markdown("#### Submission and assurance routing")
        with st.container(border=True):
            for key, value in routing:
                _render_value(st, key, value)

    for key, value in profile.items():
        if key in routing_keys or key in ("schema_version", "submitter_attestation"):
            continue
        title = SECTION_LABELS.get(key, _label(key))
        st.markdown("#### " + title)
        with st.container(border=True):
            if isinstance(value, dict):
                for field, answer in value.items():
                    _render_value(st, field, answer)
            else:
                _render_value(st, key, value)

    if "submitter_attestation" in profile:
        st.caption("Submitter declaration: " + ("confirmed" if profile["submitter_attestation"] else "not confirmed"))
