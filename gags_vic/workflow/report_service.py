"""Explicit, project-scoped persistence of VIC reports.

No implicit uploads, cross-project fallbacks, or claims of source verification.
"""
from pathlib import Path
import os
from gags_platform.workspace import init_db, get_project, save_report, latest_reports, list_reports
from gags_vic.engines.gags_vic_integrated_assessment import integrate_assessment, _verify

REPORT_NAMES = {'financial': 'financial', 'market': 'market', 'assumption': 'reconciliation', 'competition': 'competition'}
REQUIRED = tuple(REPORT_NAMES)

def database_path():
    return Path(os.environ.get('GAGS_WORKSPACE_DB', str(Path(__file__).resolve().parents[2] / 'data' / 'gags_workspace.sqlite3')))

def ensure_venture(db_path, project_id):
    project = get_project(db_path, project_id)
    if not project or project['project_type'] != 'venture' or project['status'] != 'active':
        raise ValueError('Select an active venture project before saving assessments')
    return project

def current_reports(db_path, project_id):
    ensure_venture(db_path, project_id)
    return latest_reports(db_path, project_id)

def save_assessment(db_path, project_id, report_type, report):
    if report_type not in REPORT_NAMES:
        raise ValueError('Only source-module reports can be saved with this method')
    ensure_venture(db_path, project_id)
    _verify(report, REPORT_NAMES[report_type])
    current = latest_reports(db_path, project_id)
    financial = report if report_type == 'financial' else current.get('financial')
    market = report if report_type == 'market' else current.get('market')
    if financial and report['product'] != financial['product']:
        raise ValueError('Report product does not match the saved financial report')
    if report_type == 'financial':
        others = [r for k,r in current.items() if k in ('market','assumption','competition')]
        if others and any(r.get('product') != report['product'] for r in others):
            raise ValueError('Financial product differs from saved venture evidence')
    if report_type == 'market' and financial and report.get('linked_financial_inputs_sha256') not in (None,financial['inputs_sha256']):
        raise ValueError('Market evidence links to a different financial model')
    if report_type == 'assumption':
        if not financial or not market:
            raise ValueError('Save matching financial and market reports before reconciliation')
        if report.get('financial_inputs_sha256') != financial['inputs_sha256'] or report.get('market_evidence_sha256') != market['evidence_sha256']:
            raise ValueError('Reconciliation lineage does not match saved source reports')
    # Do not silently replace or mutate any prior report; workspace creates a version.
    return save_report(db_path, project_id, report_type, report)

def integrate_saved(db_path, project_id):
    reports = current_reports(db_path, project_id)
    missing = [t for t in REQUIRED if t not in reports]
    if missing:
        raise ValueError('Missing saved reports: ' + ', '.join(missing))
    result = integrate_assessment(reports['financial'], reports['market'], reports['assumption'], reports['competition'])
    report_id = save_report(db_path, project_id, 'integrated', result)
    return report_id, result

def workflow_status(db_path, project_id):
    reports = current_reports(db_path, project_id)
    return {kind: {'saved':kind in reports, 'versions':sum(r['report_type']==kind for r in list_reports(db_path, project_id))} for kind in (*REQUIRED,'integrated')}
