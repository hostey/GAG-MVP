"""Conservative project-scoped screening for hardware scenarios.

This does NOT certify source evidence or reuse subscription-only reconciliation.
"""
import hashlib
import json
import math
from datetime import datetime, timezone
from gags_platform.workspace import get_project, latest_reports, save_report
from gags_vic.workflow.hardware_reports import latest_hardware_report
from gags_vic.workflow.hardware_evidence import list_evidence, reconcile
from gags_vic.engines.gags_vic_integrated_assessment import _verify, digest


def _number(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f'Invalid hardware {name}')
    return x


def assess_hardware(hardware, market=None, assumption=None, competition=None, *, venture_name=None, source_sha256=None):
    if not isinstance(hardware, dict) or hardware.get('model') != 'hardware_unit_sales_v1':
        raise ValueError('A hardware_unit_sales_v1 report is required')
    inputs, metrics, months = hardware.get('inputs'), hardware.get('metrics'), hardware.get('months')
    if not isinstance(inputs, dict) or not isinstance(metrics, dict) or not isinstance(months, list) or not months:
        raise ValueError('Incomplete hardware report')
    if len(months) != inputs.get('months') or not isinstance(inputs.get('months'), int):
        raise ValueError('Hardware horizon mismatch')
    npv = _number(metrics.get('npv'), 'NPV')
    contribution = _number(metrics.get('contribution_per_unit'), 'contribution')
    min_cash = _number(metrics.get('minimum_cash'), 'minimum cash')
    unmet = _number(metrics.get('unmet_demand_units'), 'unmet demand')
    if unmet < 0: raise ValueError('Negative unmet demand')
    currency = hardware.get('currency')
    if not isinstance(currency, str) or not currency.strip(): raise ValueError('Missing currency')
    if source_sha256 and hashlib.sha256(json.dumps(hardware,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf8')).hexdigest() != source_sha256:
        raise ValueError('Stored hardware report checksum mismatch')
    issues = []
    if npv <= 0: issues.append('Modeled hardware NPV is nonpositive')
    if contribution <= 0: issues.append('Nonpositive hardware unit contribution')
    if min_cash < 0: issues.append('Modeled hardware cash shortfall')
    if unmet > 0: issues.append('Inventory constraints leave modeled demand unfilled')
    coverage = {}
    for kind, report in (('market', market), ('competition', competition)):
        if report is None:
            issues.append(f'{kind.title()} evidence report missing')
            coverage[kind] = {'present':False, 'compatible':False, 'source_sha256':None}
            continue
        _verify(report,kind)
        # Existing reports identify a product by text, while hardware scenarios do not.
        # Reject mismatches if a venture name is supplied; never silently merge products.
        if venture_name and report['product'].strip() != venture_name.strip():
            raise ValueError(f'{kind} product name does not match selected venture')
        if kind == 'market':
            if report.get('linked_financial_inputs_sha256'):
                issues.append('Market evidence is linked to subscription financial assumptions, not this hardware model')
            if report.get('missing_dimensions'): issues.append('Market evidence dimensions missing')
            if report.get('unsupported_dimensions'): issues.append('Market evidence dimensions insufficiently supported')
        if kind == 'competition':
            cov = report.get('coverage') or {}
            if cov.get('competitors',0) < 2: issues.append('Limited competitor coverage')
            if cov.get('independently_checked_comparable_prices',0) == 0:
                issues.append('No independently checked comparable competitor prices')
        coverage[kind] = {'present':True, 'compatible':kind != 'market' or not bool(report.get('linked_financial_inputs_sha256')),
                          'source_sha256':digest(report)}
    # The existing reconciliation schema binds to subscription financial inputs and
    # cannot be treated as validated against hardware assumptions.
    if assumption is not None:
        _verify(assumption,'reconciliation')
        if venture_name and assumption['product'].strip() != venture_name.strip():
            raise ValueError('assumption product name does not match selected venture')
        issues.append('Saved assumption reconciliation is subscription-model-specific and is not valid for hardware')
    else:
        issues.append('Hardware-specific assumption-to-evidence reconciliation not implemented')
    coverage['assumption'] = {'present':assumption is not None,'compatible':False,
                               'source_sha256':digest(assumption) if assumption is not None else None}
    blockers = {'Modeled hardware NPV is nonpositive','Nonpositive hardware unit contribution','Modeled hardware cash shortfall'}
    gate = ('REVISE — financial scenario requires action' if any(i in blockers for i in issues)
            else 'VALIDATE — hardware evidence gaps prevent investment readiness')
    result = {'schema_version':'gags-vic-hardware-integrated-1.0','model':'hardware_unit_sales_v1',
              'product':venture_name,'currency':currency,'gate':gate,'issues':issues,
              'metrics':{'npv':npv,'contribution_per_unit':contribution,'minimum_cash':min_cash,
                         'unmet_demand_units':unmet,'monthly_break_even_units':metrics.get('monthly_break_even_units')},
              'modules':{'hardware':{'present':True,'source_sha256':source_sha256 or digest(hardware)},**coverage},
              'limitations':['Deterministic financial scenario; not a verified demand forecast or investment approval.',
                             'Hardware report stored checksum proves consistency, not economic correctness.',
                             'Market and competition reports may describe a different sales model; their evidence is not automatically verified for hardware.',
                             'Existing assumption reconciliation cannot validate hardware unit economics.',
                             'Human due diligence, source verification and model-specific validation are required.',
                             *hardware.get('limitations',[])]}
    result['assessment_sha256']=digest(result)
    return result


def integrate_saved_hardware(db, project_id, *, save=False):
    project=get_project(db,project_id)
    if not project or project['project_type']!='venture' or project['status']!='active':
        raise ValueError('Select an active venture')
    saved=latest_hardware_report(db,project_id)
    if not saved: raise ValueError('No saved hardware assessment for this venture')
    other=latest_reports(db,project_id)
    result=assess_hardware(saved['report'],other.get('market'),other.get('assumption'),
                           other.get('competition'),venture_name=project['name'],source_sha256=saved['sha256'])
    evidence_check=reconcile(saved['report'],list_evidence(db,project_id))
    result['hardware_evidence']=evidence_check
    result['modules']['hardware_assumptions']={'present':any(x['status']!='missing' for x in evidence_check['findings'].values()),'compatible':evidence_check['all_checked_and_aligned'],'source_sha256':evidence_check['sha256']}
    result['issues'] += ['Hardware evidence: '+issue for issue in evidence_check['gaps']]
    result['assessment_sha256']=digest({k:v for k,v in result.items() if k!='assessment_sha256'})
    if save:
        rid=save_report(db,project_id,'integrated',result)
        return rid,result
    return None,result
