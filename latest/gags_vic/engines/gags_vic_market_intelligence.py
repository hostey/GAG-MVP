"""GAGS-VIC Phase 2: source-traceable market evidence and commercial validation.

Offline, user-supplied evidence only. No web claims, automated verification,
market-size estimation, or probability of venture success.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any
import hashlib
import json
import math

ALLOWED_KINDS = ('customer_interview','paid_order','pilot_usage','competitor','supplier_quote','market_report','regulatory','other')
ALLOWED_STRENGTH = ('unverified','secondary','primary','transactional')
REQUIRED_DIMENSIONS = ('demand','price','competition','cost','distribution')

@dataclass(frozen=True)
class MarketEvidence:
    evidence_id: str
    dimension: str
    kind: str
    claim: str
    source: str
    observed_on: str
    strength: str
    sample_size: int = 0
    supporting_value: float | None = None
    currency: str | None = None
    limitations: str = ''


def validate_evidence(e: MarketEvidence) -> None:
    for field in ('evidence_id','dimension','claim','source','observed_on'):
        if not isinstance(getattr(e,field),str) or not getattr(e,field).strip():
            raise ValueError(f'{field} is required')
    if e.kind not in ALLOWED_KINDS: raise ValueError('Unsupported evidence kind')
    if e.strength not in ALLOWED_STRENGTH: raise ValueError('Unsupported evidence strength')
    try: datetime.strptime(e.observed_on, '%Y-%m-%d')
    except ValueError as exc: raise ValueError('observed_on must be YYYY-MM-DD') from exc
    if type(e.sample_size) is not int or e.sample_size < 0: raise ValueError('sample_size must be nonnegative integer')
    if e.supporting_value is not None and (isinstance(e.supporting_value,bool) or not isinstance(e.supporting_value,(int,float)) or not math.isfinite(e.supporting_value) or e.supporting_value < 0):
        raise ValueError('supporting_value must be finite and nonnegative')
    if e.currency and (not isinstance(e.currency,str) or len(e.currency)>8): raise ValueError('Invalid currency')


def assess_market_evidence(product: str, records: list[MarketEvidence], financial_report: dict[str,Any] | None = None) -> dict[str,Any]:
    if not product.strip(): raise ValueError('Product required')
    seen = set()
    for e in records:
        validate_evidence(e)
        if e.evidence_id in seen: raise ValueError(f'Duplicate evidence ID: {e.evidence_id}')
        seen.add(e.evidence_id)
    ordered = sorted(records,key=lambda e:e.evidence_id)
    by_dimension = {}
    for dimension in REQUIRED_DIMENSIONS:
        subset = [e for e in ordered if e.dimension == dimension]
        by_dimension[dimension] = {
            'records': len(subset),
            'primary_or_transactional': sum(e.strength in ('primary','transactional') for e in subset),
            'transactional': sum(e.strength == 'transactional' for e in subset),
            'sources': len({e.source.strip().casefold() for e in subset}),
            'evidence_ids': [e.evidence_id for e in subset],
        }
    missing = [d for d,v in by_dimension.items() if v['records']==0]
    unsupported = [d for d,v in by_dimension.items() if v['primary_or_transactional']==0]
    warnings = []
    if not records: warnings.append('No market evidence supplied; commercial claims remain unsupported.')
    if missing: warnings.append('Missing evidence dimensions: '+', '.join(missing))
    if unsupported: warnings.append('No first-party or transactional evidence for: '+', '.join(unsupported))
    if not any(e.kind=='paid_order' and e.strength=='transactional' for e in records):
        warnings.append('No verified paid-order evidence supplied; willingness to pay remains unconfirmed.')
    warnings.append('Evidence strength and source identity are self-declared, not independently authenticated.')
    if financial_report is not None:
        if financial_report.get('product') != product: raise ValueError('Financial report product differs')
        if financial_report.get('schema_version') != 'gags-vic-1.0': raise ValueError('Unsupported financial report schema')
        warnings.append('Phase 1 recurring-customer financial assumptions are not automatically reconciled with market records.')
    # This is a readiness gate, not a probability or composite numerical score.
    if missing or unsupported:
        gate = 'EVIDENCE GAP — targeted market validation required'
    elif not any(e.kind=='paid_order' and e.strength=='transactional' for e in records):
        gate = 'DEMAND VALIDATION — obtain real purchasing evidence'
    else:
        gate = 'HUMAN REVIEW — market evidence present, commercial viability unproven'
    data = [asdict(e) for e in ordered]
    canonical = json.dumps(data,sort_keys=True,separators=(',', ':'),allow_nan=False)
    return {
        'schema_version':'gags-vic-market-1.0', 'product':product,
        'evidence_sha256':hashlib.sha256(canonical.encode('utf-8')).hexdigest(),
        'evidence':data, 'dimension_coverage':by_dimension,
        'missing_dimensions':missing, 'unsupported_dimensions':unsupported,
        'market_gate':gate,'warnings':warnings,
        'linked_financial_inputs_sha256':financial_report.get('inputs_sha256') if financial_report else None,
        'limitations':[
            'No external research or independent source verification is performed.',
            'Source records may be biased, outdated, duplicated across underlying populations or incomplete.',
            'No TAM/SAM/SOM or success probability is inferred from sparse records.',
            'The gate is a screening aid, not investment approval.',
        ]
    }


def export_market_json(report:dict[str,Any])->str:
    return json.dumps(report,indent=2,sort_keys=True,allow_nan=False)
