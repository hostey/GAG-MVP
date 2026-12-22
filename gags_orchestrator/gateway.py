"""Local pilot gateway. No approval or authorization claims."""
import hashlib, json, uuid
from gags_platform.workspace import connect, utc_now

KINDS=('AI software','Conventional software','Hardware / IoT','AI-enabled hardware','Research invention')

def canonical(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,ensure_ascii=False)

def digest(raw):
    return hashlib.sha256(raw.encode()).hexdigest()

def init(db):
    with connect(db) as c:
        c.execute('''CREATE TABLE IF NOT EXISTS gateway_versions(id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES projects(id), version TEXT NOT NULL, profile TEXT NOT NULL, created TEXT NOT NULL, UNIQUE(project_id,version))''')
        c.execute('''CREATE TABLE IF NOT EXISTS gateway_runs(id TEXT PRIMARY KEY, version_id TEXT NOT NULL REFERENCES gateway_versions(id), payload TEXT NOT NULL, sha256 TEXT NOT NULL, created TEXT NOT NULL)''')

def active(c,pid):
    if not c.execute("SELECT 1 FROM projects WHERE id=? AND status='active' AND project_type='venture'",(pid,)).fetchone():
        raise ValueError('Active venture required')

def register(db,pid,version,kind,claims):
    version=version.strip(); claims=claims.strip()
    if kind not in KINDS or not version or len(version)>100 or not claims or len(claims)>10000: raise ValueError('Valid type, version and claims required')
    vid=str(uuid.uuid4())
    with connect(db) as c:
        active(c,pid)
        c.execute('INSERT INTO gateway_versions VALUES (?,?,?,?,?)',(vid,pid,version,canonical({'kind':kind,'claims':claims}),utc_now()))
    return vid

def versions(db,pid):
    with connect(db) as c:
        active(c,pid)
        return [dict(r) for r in c.execute('SELECT * FROM gateway_versions WHERE project_id=? ORDER BY rowid DESC',(pid,))]

def plan(kind):
    if kind not in KINDS: raise ValueError('Unknown type')
    tasks={'technical':'external_test_required','security':'scope_review_required','market':'evidence_required','financial':'evidence_required','assurance':'independent_review_required'}
    tasks['binary_classifier']='prediction_data_required' if kind in ('AI software','AI-enabled hardware') else 'applicability_review_required'
    if kind in ('Hardware / IoT','AI-enabled hardware'): tasks['hardware']='physical_test_required'
    return tasks

def run(db,pid,vid,frame=None,truth=None,prediction=None,group=None,source_sha256=None):
    with connect(db) as c:
        active(c,pid)
        v=c.execute('SELECT * FROM gateway_versions WHERE id=? AND project_id=?',(vid,pid)).fetchone()
        if not v: raise ValueError('Version not found in selected venture')
        profile=json.loads(v['profile']); tasks=plan(profile['kind']); scientific=None
        if frame is not None:
            if tasks['binary_classifier']!='prediction_data_required': raise ValueError('Binary evaluation not planned for this type')
            from gags_investigation import evaluate_binary_classifier
            scientific=evaluate_binary_classifier(frame,truth,prediction,group,n_bootstrap=0,seed=42,dataset_label='gateway upload')
            tasks['binary_classifier']='computed_unreviewed'
        reports=[]; seen=set()
        for r in c.execute('SELECT id,report_type,payload,sha256,created_at FROM project_reports WHERE project_id=? ORDER BY created_at DESC,rowid DESC',(pid,)):
            if r['report_type'] in seen: continue
            seen.add(r['report_type']); valid=digest(r['payload'])==r['sha256']
            reports.append({'id':r['id'],'type':r['report_type'],'created':r['created_at'],'sha256':r['sha256'],'integrity':'matched' if valid else 'mismatch','status':'version_unlinked_unreviewed' if valid else 'blocked','payload':json.loads(r['payload']) if valid else None})
        result={'schema':1,'project_id':pid,'version_id':vid,'version':v['version'],'profile':profile,'tasks':tasks,'scientific':scientific,'uploaded_csv_sha256':source_sha256,'commercial_reports':reports,'decision':'not_assessed','governed_reliance':False,'limitations':['Product identity and dataset provenance are submitter-declared.','Commercial reports are historical project records, not linked to this product version.','No independent review, safety clearance or formal gate integration.','No bootstrap intervals in this sprint.']}
        raw=canonical(result); rid=str(uuid.uuid4())
        c.execute('INSERT INTO gateway_runs VALUES (?,?,?,?,?)',(rid,vid,raw,digest(raw),utc_now()))
    return rid

def history(db,pid,vid):
    with connect(db) as c:
        active(c,pid)
        rows=c.execute('SELECT r.* FROM gateway_runs r JOIN gateway_versions v ON v.id=r.version_id WHERE v.project_id=? AND v.id=? ORDER BY r.rowid DESC',(pid,vid))
        return [{'id':r['id'],'created':r['created'],'report':json.loads(r['payload']) if digest(r['payload'])==r['sha256'] else None} for r in rows]
