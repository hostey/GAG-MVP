"""Project-scoped financial form defaults and state guards (Streamlit-independent)."""
from dataclasses import asdict
from gags_venture_viability import VentureInputs, EVIDENCE_FIELDS, EVIDENCE_LEVELS

FIELDS = tuple(asdict(VentureInputs(name='example')).keys())

def financial_defaults(saved_report=None, project_name=''):
    defaults = asdict(VentureInputs(name=project_name or 'New venture'))
    if saved_report is None:
        return defaults
    if not isinstance(saved_report, dict) or not isinstance(saved_report.get('inputs'), dict):
        raise ValueError('Saved financial report has no valid inputs')
    raw = saved_report['inputs']
    if any(k not in raw for k in FIELDS):
        raise ValueError('Saved financial report is missing required inputs')
    loaded = {key: raw[key] for key in FIELDS}
    model = VentureInputs(**loaded)
    # Validate by evaluating to avoid silently displaying invalid legacy values.
    from gags_venture_viability import validate_inputs
    validate_inputs(model)
    return asdict(model)

def project_changed(previous_project, current_project):
    return previous_project != current_project

def report_belongs_to_project(report, project_id, evaluated_project_id):
    return bool(project_id and report and evaluated_project_id == project_id)
