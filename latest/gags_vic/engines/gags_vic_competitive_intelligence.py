"""GAGS-VIC Phase 4: source-traceable competitor research and conservative analysis.

Optional Brave Search API discovery retrieves leads, NOT verified claims. No automatic
investment recommendation, price comparison without matched units, or market sizing.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from datetime import date
from urllib.parse import urlparse, urlencode
from urllib.request import Request, urlopen
from typing import Any
import hashlib
import json
import math

SCHEMA = 'gags-vic-competitive-1.0'
KINDS = ('direct','indirect','substitute')
STATUSES = ('unverified','source_observed','independently_checked')

def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()

@dataclass(frozen=True)
class CompetitorEvidence:
    evidence_id: str
    competitor: str
    kind: str
    offering: str
    source_url: str
    observed_on: str
    claim: str
    status: str = 'unverified'
    price: float | None = None
    currency: str = ''
    price_unit: str = ''
    segment: str = ''
    geography: str = ''
    limitations: str = ''


def _validate(e: CompetitorEvidence, as_of: date) -> list[str]:
    for k in ('evidence_id','competitor','kind','offering','source_url','observed_on','claim'):
        if not isinstance(getattr(e,k),str) or not getattr(e,k).strip():
            raise ValueError(f'{k} required')
    if e.kind not in KINDS or e.status not in STATUSES:
        raise ValueError('Invalid kind or verification status')
    u = urlparse(e.source_url)
    if u.scheme not in ('https','http') or not u.hostname or u.username or u.password:
        raise ValueError('Source must be an HTTP(S) URL without credentials')
    try: observed = date.fromisoformat(e.observed_on)
    except ValueError as exc: raise ValueError('observed_on must be YYYY-MM-DD') from exc
    if e.price is not None and (isinstance(e.price,bool) or not isinstance(e.price,(float,int)) or not math.isfinite(e.price) or e.price < 0):
        raise ValueError('price must be finite and nonnegative')
    if e.price is not None and (not e.currency.strip() or not e.price_unit.strip()):
        raise ValueError('price requires currency and unit (e.g. NGN per month)')
    warnings = []
    if observed > as_of: warnings.append('Future observation date')
    if (as_of - observed).days > 365: warnings.append('Source older than 365 days')
    if e.status == 'unverified': warnings.append('Claim not independently verified')
    if e.price is None: warnings.append('No structured price evidence')
    return warnings


def analyze_competitors(product: str, records: list[CompetitorEvidence], *,
                        as_of: str | None = None, target_currency: str = '',
                        target_price_unit: str = '') -> dict:
    if not isinstance(product,str) or not product.strip(): raise ValueError('Product required')
    today = date.fromisoformat(as_of) if as_of else date.today()
    ids: set[str] = set()
    rows = []
    for e in records:
        warnings = _validate(e,today)
        if e.evidence_id in ids: raise ValueError(f'Duplicate evidence_id: {e.evidence_id}')
        ids.add(e.evidence_id)
        rows.append({**asdict(e),'warnings':warnings})
    rows.sort(key=lambda x:x['evidence_id'])
    grouped: dict[str,dict] = {}
    for row in rows:
        name = row['competitor'].strip().casefold()
        item = grouped.setdefault(name,{'competitor':row['competitor'].strip(),'evidence_ids':[], 'kinds':set(), 'warnings':[], 'price_observations':[]})
        item['evidence_ids'].append(row['evidence_id'])
        item['kinds'].add(row['kind'])
        item['warnings'].extend(row['warnings'])
        if row['price'] is not None:
            item['price_observations'].append({'evidence_id':row['evidence_id'],'price':row['price'],'currency':row['currency'],'unit':row['price_unit'],'status':row['status']})
    competitors = []
    for item in grouped.values():
        item['kinds'] = sorted(item['kinds'])
        item['warnings'] = sorted(set(item['warnings']))
        competitors.append(item)
    comparable = [r for r in rows if r['price'] is not None and r['currency'].casefold() == target_currency.casefold() and r['price_unit'].casefold() == target_price_unit.casefold() and target_currency and target_price_unit]
    verified_comparable = [r for r in comparable if r['status'] == 'independently_checked']
    warnings = ['Evidence and verification statuses are user-declared; URLs are not automatically authenticated.']
    if not records: warnings.append('No competitor evidence; market position unknown.')
    if not verified_comparable: warnings.append('No independently checked comparable price observations.')
    if len(grouped) < 2: warnings.append('Fewer than two competitors represented; competitive coverage is limited.')
    result = {'schema_version':SCHEMA,'product':product,'as_of':today.isoformat(),
              'records':rows,'competitors':sorted(competitors,key=lambda x:x['competitor'].casefold()),
              'coverage':{'records':len(rows),'competitors':len(grouped),'direct_competitors':sum('direct' in c['kinds'] for c in competitors),
                          'unverified_records':sum(r['status']=='unverified' for r in rows),
                          'comparable_prices':len(comparable),'independently_checked_comparable_prices':len(verified_comparable)},
              'price_comparisons':[{'competitor':r['competitor'],'price':r['price'],'currency':r['currency'],'unit':r['price_unit'],
                                    'evidence_id':r['evidence_id'],'status':r['status']} for r in comparable],
              'decision_gate':('RESEARCH REQUIRED — insufficient competitive evidence' if len(grouped)<2 or not verified_comparable else
                               'HUMAN REVIEW — competitive evidence assembled; market advantage unproven'),
              'warnings':warnings,
              'limitations':['No inference of market share, market size, product superiority, or profitability.',
                             'Prices are only compared when currency and unit labels exactly match; product scope may still differ.',
                             'A source URL or API search snippet does not establish the truth of a claim.']}
    result['assessment_sha256'] = _digest(result)
    return result


def discover_competitor_leads(query: str, *, api_key: str, count: int = 8, timeout: int = 12) -> list[dict]:
    """Optional Brave Search API integration. Returns unverified leads only.

    Network access occurs only when called explicitly by the user, with their own key.
    """
    if not query.strip(): raise ValueError('Search query required')
    if not api_key.strip(): raise ValueError('BRAVE_SEARCH_API_KEY required')
    if not 1 <= count <= 20: raise ValueError('count must be 1..20')
    url = 'https://api.search.brave.com/res/v1/web/search?' + urlencode({'q':query,'count':count})
    req = Request(url,headers={'Accept':'application/json','X-Subscription-Token':api_key})
    with urlopen(req,timeout=timeout) as response:
        data = json.load(response)
    return [{'title':str(x.get('title','')),'url':str(x.get('url','')),'snippet':str(x.get('description','')),
             'verification':'unverified_search_lead'} for x in data.get('web',{}).get('results',[])[:count]
            if isinstance(x,dict) and urlparse(str(x.get('url',''))).scheme in ('http','https')]


def export_competitive_json(report: dict) -> str:
    return json.dumps(report,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)
