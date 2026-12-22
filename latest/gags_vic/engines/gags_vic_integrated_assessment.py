"""GAGS-VIC Phase 5: integrity-checked cross-module screening, not investment approval."""
from __future__ import annotations
import hashlib
import json
import math
from typing import Any

SCHEMAS = {'financial':'gags-vic-1.0','market':'gags-vic-market-1.0','reconciliation':'gags-vic-reconciliation-1.0','competition':'gags-vic-competitive-1.0'}

def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()

def _verify(report: dict, key: str) -> None:
    if not isinstance(report,dict) or report.get('schema_version') != SCHEMAS[key]:
        raise ValueError(f'Invalid {key} report schema')
    if not isinstance(report.get('product'),str) or not report['product'].strip():
        raise ValueError(f'Missing {key} product')
    if key == 'financial':
        if not isinstance(report.get('inputs'),dict) or report.get('inputs_sha256') != digest(report['inputs']):
            raise ValueError('Financial input integrity check failed')
    if key == 'market':
        evidence = report.get('evidence')
        if not isinstance(evidence,list) or any(not isinstance(e,dict) or not e.get('evidence_id') for e in evidence):
            raise ValueError('Malformed market evidence')
        ids = [e['evidence_id'] for e in evidence]
        if len(ids) != len(set(ids)) or report.get('evidence_sha256') != digest(sorted(evidence,key=lambda e:e['evidence_id'])):
            raise ValueError('Market evidence integrity check failed')
    if key in ('competition','reconciliation'):
        expected = report.get('assessment_sha256')
        body = {k:v for k,v in report.items() if k != 'assessment_sha256'}
        if not isinstance(expected,str) or expected != digest(body):
            raise ValueError(f'{key} assessment integrity check failed')

def integrate_assessment(financial: dict, market: dict | None = None,
                         reconciliation: dict | None = None, competition: dict | None = None) -> dict:
    """Conservatively consolidate independent reports; fail closed on conflicts."""
    reports = {'financial':financial,'market':market,'reconciliation':reconciliation,'competition':competition}
    for name, report in reports.items():
        if report is not None: _verify(report,name)
    product = financial['product']
    for name, report in reports.items():
        if report is not None and report['product'] != product:
            raise ValueError(f'{name} product mismatch')
    if market and market.get('linked_financial_inputs_sha256') not in (None, financial['inputs_sha256']):
        raise ValueError('Market report references different financial inputs')
    if reconciliation:
        if market is None: raise ValueError('Reconciliation requires market report')
        if reconciliation.get('financial_inputs_sha256') != financial['inputs_sha256'] or reconciliation.get('market_evidence_sha256') != market['evidence_sha256']:
            raise ValueError('Reconciliation evidence/financial lineage mismatch')
    issues = []
    if market is None: issues.append('Market evidence report missing')
    if reconciliation is None: issues.append('Assumption reconciliation report missing')
    if competition is None: issues.append('Competitive intelligence report missing')
    metrics = financial.get('metrics',{})
    npv = metrics.get('npv')
    if not isinstance(npv,(int,float)) or isinstance(npv,bool) or not math.isfinite(npv):
        raise ValueError('Financial NPV is invalid')
    if npv <= 0: issues.append('Modeled NPV is nonpositive')
    if metrics.get('contribution_per_customer',0) <= 0: issues.append('Nonpositive unit contribution')
    if metrics.get('minimum_cash_balance',0) < 0: issues.append('Modeled funding shortfall')
    if financial.get('weak_evidence_fields'): issues.append('Financial evidence labels remain weak')
    if market:
        if market.get('missing_dimensions'): issues.append('Market evidence dimensions missing')
        if market.get('unsupported_dimensions'): issues.append('Market evidence dimensions insufficiently supported')
    if reconciliation:
        if reconciliation.get('conflict_count',0): issues.append('Conflicting assumption evidence')
        if reconciliation.get('qualified_link_count',0): issues.append('Assumption links require qualification')
        if reconciliation.get('assumption_coverage',{}).get('unlinked'): issues.append('Financial assumptions not linked to evidence')
    if competition:
        if competition.get('coverage',{}).get('independently_checked_comparable_prices',0) == 0:
            issues.append('No independently checked comparable competitor prices')
        if competition.get('coverage',{}).get('competitors',0) < 2: issues.append('Limited competitor coverage')
    if any(x in issues for x in ('Nonpositive unit contribution','Modeled funding shortfall','Modeled NPV is nonpositive','Conflicting assumption evidence')):
        gate = 'REVISE — economic or evidence conflicts require action'
    elif issues:
        gate = 'VALIDATE — evidence gaps prevent commercial readiness review'
    else:
        gate = 'HUMAN REVIEW — preliminary screening complete; no investment approval'
    result = {'schema_version':'gags-vic-integrated-1.0','product':product,'currency':financial.get('currency'),
              'gate':gate,'issues':issues,'metrics':{k:metrics.get(k) for k in ('npv','contribution_margin','contribution_per_customer','minimum_cash_balance','payback_month_within_horizon','total_revenue')},
              'modules':{name:{'present':report is not None,'source_sha256':digest(report) if report is not None else None,
                                'original_gate':(report.get('decision_gate') or report.get('market_gate')) if report is not None else None}
                         for name,report in reports.items()},
              'limitations':['A screening synthesis, not investment approval or a probability of profitability.',
                             'SHA-256 verifies report consistency, not source authenticity.',
                             'Competition evidence remains user-declared; independent checks are not authenticated by this module.',
                             'Financial model may omit working capital, financing, tax jurisdiction and product-specific economics.',
                             'Cross-module gate checks are conservative heuristics, not calibrated predictions.']}
    result['assessment_sha256'] = digest(result)
    return result

def export_integrated_json(report: dict) -> str:
    return json.dumps(report,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)
