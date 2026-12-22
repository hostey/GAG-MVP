"""Pure helpers to prevent cross-project VIC report leakage."""

def switched(previous, current):
    return previous != current

def belongs(report, project_id, produced_for):
    return bool(project_id and isinstance(report, dict) and produced_for == project_id)

def product_for_project(saved_reports, project_name):
    financial = saved_reports.get('financial') or {}
    market = saved_reports.get('market') or {}
    return financial.get('product') or market.get('product') or project_name

def source_status(saved_reports):
    return {kind: kind in saved_reports for kind in ('financial','market','assumption','competition')}
