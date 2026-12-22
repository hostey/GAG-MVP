"""GAGS-VIC Phase 3: conservative, auditable reconciliation of financial inputs with evidence.

No external source authentication, market research retrieval, or investment approval.
"""
from __future__ import annotations
import hashlib
import json
import math
from datetime import date
from typing import Any

# Financial input -> market evidence dimension. Values are comparable only when
# their semantics and units match; the mapping alone does NOT establish that.
ASSUMPTION_DIMENSIONS = {
    'price': 'price', 'variable_cost': 'cost', 'fixed_monthly_cost': 'cost',
    'starting_customers': 'demand', 'monthly_new_customers': 'demand',
    'monthly_churn_rate': 'demand', 'acquisition_cost_per_new_customer': 'distribution',
    'initial_investment': 'cost',
}
NUMERIC_ASSUMPTIONS = set(ASSUMPTION_DIMENSIONS)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def reconcile_assumptions(financial: dict, market: dict, links: list[dict], *,
                          tolerance: float = 0.15, as_of: str | None = None,
                          max_age_days: int = 365) -> dict:
    """Assess *declared* source-to-assumption links without inventing unit conversions.

    Each link: assumption, evidence_id, relation (supports|contradicts|context),
    optional comparable (bool), optional note. Numeric comparisons require
    comparable=true, same currency where applicable, and an explicit evidence
    supporting_value. Units must be checked by the analyst before setting comparable.
    """
    if financial.get('schema_version') != 'gags-vic-1.0':
        raise ValueError('Unsupported financial report schema')
    if market.get('schema_version') != 'gags-vic-market-1.0':
        raise ValueError('Unsupported market report schema')
    if financial.get('product') != market.get('product'):
        raise ValueError('Product names do not match')
    if not _finite_number(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError('tolerance must be between 0 and 1')
    if type(max_age_days) is not int or max_age_days < 0:
        raise ValueError('max_age_days must be a nonnegative integer')
    today = date.fromisoformat(as_of) if as_of else date.today()
    inputs = financial.get('inputs', {})
    evidence = market.get('evidence', [])
    if not isinstance(inputs, dict) or not isinstance(evidence, list) or not isinstance(links, list):
        raise ValueError('Invalid report or link structure')
    by_id = {}
    for item in evidence:
        if not isinstance(item, dict) or not item.get('evidence_id'):
            raise ValueError('Invalid evidence record')
        if item['evidence_id'] in by_id:
            raise ValueError('Duplicate evidence IDs')
        by_id[item['evidence_id']] = item
    if market.get('evidence_sha256') != _digest(sorted(evidence, key=lambda e: e['evidence_id'])):
        raise ValueError('Market evidence fingerprint mismatch')
    if financial.get('inputs_sha256') != _digest(inputs):
        raise ValueError('Financial inputs fingerprint mismatch')
    currency = financial.get('currency')
    findings = []
    seen = set()
    for link in links:
        if not isinstance(link, dict): raise ValueError('Invalid link')
        field, eid, relation = link.get('assumption'), link.get('evidence_id'), link.get('relation')
        if field not in ASSUMPTION_DIMENSIONS or field not in inputs:
            raise ValueError(f'Unknown or absent financial assumption: {field}')
        if eid not in by_id: raise ValueError(f'Unknown evidence ID: {eid}')
        if relation not in ('supports', 'contradicts', 'context'):
            raise ValueError('relation must be supports, contradicts, or context')
        if (field, eid) in seen: raise ValueError('Duplicate assumption/evidence link')
        seen.add((field, eid))
        item = by_id[eid]
        if item.get('dimension') != ASSUMPTION_DIMENSIONS[field]:
            raise ValueError(f'Evidence dimension mismatch for {field}: {eid}')
        comparable = link.get('comparable', False)
        if type(comparable) is not bool: raise ValueError('comparable must be boolean')
        value, estimate = item.get('supporting_value'), inputs[field]
        observed = date.fromisoformat(item['observed_on'])
        age = (today - observed).days
        stale = age > max_age_days or age < 0
        same_currency = not item.get('currency') or item.get('currency') == currency
        numerical = None
        issue = []
        if stale: issue.append('Evidence outside permitted date window')
        if not same_currency: issue.append('Currency mismatch; no FX conversion performed')
        if comparable:
            if not _finite_number(value) or not _finite_number(estimate):
                issue.append('Comparable numeric value missing or invalid')
            elif not same_currency:
                issue.append('Numeric comparison blocked')
            else:
                # Symmetric relative difference, handles a zero reference safely.
                difference = abs(float(value) - float(estimate))
                scale = max(abs(float(value)), abs(float(estimate)), 1e-12)
                numerical = {'assumed': estimate, 'observed': value,
                             'relative_difference': round(difference / scale, 6),
                             'outside_tolerance': difference / scale > tolerance}
                if numerical['outside_tolerance']:
                    issue.append('Declared comparable values differ beyond tolerance')
        else:
            issue.append('Not numerically comparable; no unit/period validation')
        if item.get('strength') in ('unverified', 'secondary'):
            issue.append('Evidence strength insufficient for direct validation')
        if relation == 'contradicts': issue.append('Analyst-declared contradictory evidence')
        if relation == 'supports' and numerical and numerical['outside_tolerance']:
            issue.append('Support claim conflicts with numeric comparison')
        findings.append({'assumption': field, 'evidence_id': eid, 'relation': relation,
                         'source': item.get('source'), 'strength': item.get('strength'),
                         'observed_on': item['observed_on'], 'stale': stale,
                         'comparable': comparable, 'numeric_check': numerical,
                         'issues': issue, 'note': str(link.get('note', ''))})
    linked = {f['assumption'] for f in findings}
    unlinked = sorted(set(ASSUMPTION_DIMENSIONS).intersection(inputs) - linked)
    conflicts = [f for f in findings if f['relation'] == 'contradicts' or
                 (f['numeric_check'] and f['numeric_check']['outside_tolerance'])]
    unresolved = [f for f in findings if f['issues']]
    # Never equate self-declared evidence with verified sales or costs.
    gate = ('REVISE — contradictory commercial evidence' if conflicts else
            'VALIDATE — missing or qualified assumption evidence' if unlinked or unresolved else
            'HUMAN REVIEW — evidence linked; independent verification pending')
    result = {'schema_version': 'gags-vic-reconciliation-1.0', 'product': financial['product'],
              'financial_inputs_sha256': financial['inputs_sha256'],
              'market_evidence_sha256': market['evidence_sha256'],
              'assumption_coverage': {'linked': sorted(linked), 'unlinked': unlinked},
              'findings': findings, 'conflict_count': len(conflicts),
              'qualified_link_count': len(unresolved), 'decision_gate': gate,
              'limitations': ['Links and comparability are analyst declarations, not authenticated facts.',
                              'Supporting values require matching units, periods, and population definitions.',
                              'No live competitor search, market sizing, causal inference, or profitability probability.',
                              'Evidence links do not override financial assumptions or automatically update forecasts.']}
    result['assessment_sha256'] = _digest(result)
    return result


def export_reconciliation_json(report: dict) -> str:
    return json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
