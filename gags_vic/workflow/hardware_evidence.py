"""Project-scoped, append-only evidence claims and conservative hardware reconciliation."""
import hashlib
import json
import math
import uuid
from datetime import datetime, timezone
from gags_platform.workspace import connect, init_db

FIELDS = {
    'unit_price': 'Selling price / unit',
    'unit_cost': 'Supplier or production cost / unit',
    'other_variable_cost_per_unit': 'Other variable cost / unit',
    'units_sold_monthly': 'Monthly unit demand',
    'units_purchased_monthly': 'Monthly procurement volume',
    'fixed_cost_monthly': 'Monthly fixed costs',
    'marketing_monthly': 'Monthly marketing costs',
    'initial_capex': 'Initial capital expenditure',
}
STATUSES = ('unverified', 'internally_reviewed', 'independently_checked')

def init_evidence(db):
    init_db(db)
    with connect(db) as c:
        c.execute('''CREATE TABLE IF NOT EXISTS vic_hardware_evidence (
            id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
            field TEXT NOT NULL, claimed_value REAL NOT NULL, currency TEXT NOT NULL,
            source_type TEXT NOT NULL, source_reference TEXT NOT NULL,
            observed_on TEXT NOT NULL, verification_status TEXT NOT NULL,
            notes TEXT NOT NULL, created_at TEXT NOT NULL)''')
        c.execute('CREATE INDEX IF NOT EXISTS idx_hw_evidence ON vic_hardware_evidence(project_id,field,created_at)')

def add_evidence(db, project_id, *, field, claimed_value, currency, source_type, source_reference, observed_on, verification_status='unverified', notes=''):
    if field not in FIELDS: raise ValueError('Unknown hardware assumption')
    if isinstance(claimed_value,bool) or not isinstance(claimed_value,(int,float)) or not math.isfinite(claimed_value) or claimed_value < 0: raise ValueError('Evidence value must be finite and nonnegative')
    if verification_status not in STATUSES: raise ValueError('Invalid verification status')
    if not currency.strip() or len(currency)>8: raise ValueError('Invalid currency')
    if not source_type.strip() or not source_reference.strip(): raise ValueError('Source type and reference required')
    from datetime import date
    try: observed=date.fromisoformat(observed_on)
    except (TypeError,ValueError): raise ValueError('Observed date must be YYYY-MM-DD')
    if observed > datetime.now(timezone.utc).date(): raise ValueError('Evidence date cannot be in the future')
    if any(len(s)>1000 for s in (source_type,source_reference,notes)): raise ValueError('Evidence text too long')
    init_evidence(db)
    now=datetime.now(timezone.utc).isoformat(timespec='microseconds')
    eid=uuid.uuid4().hex
    with connect(db) as c:
        project=c.execute('SELECT project_type,status FROM projects WHERE id=?',(project_id,)).fetchone()
        if not project or project['project_type']!='venture' or project['status']!='active': raise ValueError('Active venture required')
        c.execute('INSERT INTO vic_hardware_evidence VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                  (eid,project_id,field,float(claimed_value),currency.upper().strip(),source_type.strip(),source_reference.strip(),observed_on,verification_status,notes.strip(),now))
    return eid

def list_evidence(db, project_id):
    init_evidence(db)
    with connect(db) as c:
        return [dict(row) for row in c.execute('SELECT * FROM vic_hardware_evidence WHERE project_id=? ORDER BY created_at DESC,rowid DESC',(project_id,))]

def reconcile(hardware, evidence, *, tolerance=0.05):
    if hardware.get('model')!='hardware_unit_sales_v1' or not isinstance(hardware.get('inputs'),dict): raise ValueError('Hardware financial report required')
    if not 0 <= tolerance <= 1: raise ValueError('Invalid tolerance')
    inputs=hardware['inputs']; currency=hardware['currency'].upper()
    findings={}; blockers=[]
    for field,label in FIELDS.items():
        target=inputs.get(field)
        if isinstance(target,bool) or not isinstance(target,(int,float)) or not math.isfinite(target): raise ValueError('Invalid financial assumption: '+field)
        matches=[r for r in evidence if r['field']==field and r['currency'].upper()==currency]
        # Never choose a convenient older claim: use the latest dated claim, with insertion as tie-break.
        matches.sort(key=lambda r:(r['observed_on'],r['created_at'],r['id']),reverse=True)
        if not matches:
            status='missing'; blockers.append(label+': no same-currency evidence')
            findings[field]={'status':status,'financial_value':target,'evidence_value':None,'evidence_id':None}
            continue
        item=matches[0]; claimed=item['claimed_value']
        aligned=abs(target-claimed) <= tolerance*max(abs(target),abs(claimed),1)
        status=('aligned_checked' if item['verification_status']=='independently_checked' else 'aligned_unverified') if aligned else 'mismatch'
        if status!='aligned_checked': blockers.append(label+': '+status)
        findings[field]={'status':status,'financial_value':target,'evidence_value':claimed,
                         'evidence_id':item['id'],'source_reference':item['source_reference'],
                         'verification_status':item['verification_status'],'observed_on':item['observed_on']}
    payload={'schema_version':'gags-hardware-evidence-1.0','currency':currency,'findings':findings,
             'gaps':blockers,'all_checked_and_aligned':not blockers,
             'limitations':['Verification status is user-declared, not independently authenticated by GAGS.',
                            'Numeric alignment does not establish demand, commercial viability or source authenticity.',
                            'No evidence expiry rule or supplier-document authentication is implemented.',
                            'The latest dated same-currency claim is compared; conflicting older claims require human review.']}
    payload['sha256']=hashlib.sha256(json.dumps(payload,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return payload
