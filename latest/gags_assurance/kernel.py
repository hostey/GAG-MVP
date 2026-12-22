"""Version-scoped scientific kernel. Local trusted-operator pilot."""
import csv, io, math, uuid, statistics
from scipy.stats import t, beta
from gags_orchestrator.gateway import connect, active, canonical, digest, utc_now
from gags_assurance.adaptive import compile_plan

METHODS={'mean':'Mean measurement (Student t interval)','proportion':'Binary success proportion (exact interval)'}
def genome(purpose, description, mechanisms, risks, dependencies, stakeholders, claims):
    if not purpose.strip() or not dependencies.strip() or not stakeholders.strip(): raise ValueError('Purpose, dependencies and stakeholders required')
    if not claims: raise ValueError('At least one claim required')
    for c in claims:
        if c['method'] not in METHODS or c['direction'] not in ('minimum','maximum') or not math.isfinite(c['target']) or not c['unit'].strip(): raise ValueError('Invalid claim')
        if c['method']=='proportion' and not 0<=c['target']<=1: raise ValueError('Proportion target must be 0–1')
    plan=compile_plan(description,[c['text'] for c in claims],mechanisms,risks)
    return dict(schema=1,purpose=purpose,dependencies=dependencies,stakeholders=stakeholders,claims=claims,plan=plan)

def evaluate(claim, raw):
    if len(raw)>5_000_000: raise ValueError('CSV exceeds 5 MB')
    reader=csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
    if reader.fieldnames!=['value']: raise ValueError('CSV must have exactly one column: value')
    x=[float(r['value']) for r in reader]
    if not 2<=len(x)<=100000 or not all(math.isfinite(v) for v in x): raise ValueError('Require 2–100000 finite observations')
    n=len(x); m=statistics.mean(x)
    if claim['method']=='proportion':
        if any(v not in (0,1) for v in x): raise ValueError('Binary observations required')
        k=int(sum(x)); lo=0. if k==0 else float(beta.ppf(.025,k,n-k+1)); hi=1. if k==n else float(beta.ppf(.975,k+1,n-k))
    elif claim['method']=='mean':
        if statistics.stdev(x)==0: raise ValueError('Zero observed variance: measurement uncertainty requires separate assessment')
        margin=float(t.ppf(.975,n-1))*statistics.stdev(x)/math.sqrt(n); lo=m-margin; hi=m+margin
    else: raise ValueError('Unsupported method')
    target=claim['target']; minimum=claim['direction']=='minimum'
    status='supports' if (lo>=target if minimum else hi<=target) else 'contradicts' if (hi<target if minimum else lo>target) else 'inconclusive'
    import hashlib
    return dict(n=n,estimate=m,lower=lo,upper=hi,status=status,sha256=hashlib.sha256(raw).hexdigest(),assumptions='Independent representative observations; mean interval assumes approximately normal sampling distribution. No multiplicity correction. Unverified measurement provenance.',method=claim['method'],unit=claim['unit'])

def graph(g, results):
    nodes=[]; edges=[]
    for i,c in enumerate(g['claims']):
        cid=f'claim:{i}'; nodes.append(dict(id=cid,type='claim',text=c['text']))
        for j,r in enumerate(results.get(str(i),[])):
            eid=f'evidence:{i}:{j}'; fid=f'finding:{i}:{j}'
            nodes.extend([dict(id=eid,type='evidence',sha256=r['sha256']),dict(id=fid,type='finding',**r)])
            edges.extend([dict(source=eid,target=fid,relation='computed_from'),dict(source=fid,target=cid,relation=r['status'])])
        states={r['status'] for r in results.get(str(i),[])}
        if {'supports','contradicts'}<=states: nodes.append(dict(id=f'conflict:{i}',type='contradiction',text='Conflicting evidence; investigate comparability')); edges.append(dict(source=f'conflict:{i}',target=cid,relation='requires_review'))
    return dict(nodes=nodes,edges=edges,deployment_authorized=False)

def save(db,pid,vid,g,results):
    payload=dict(genome=g,results=results,graph=graph(g,results)); raw=canonical(payload); rid=str(uuid.uuid4())
    with connect(db) as c:
        active(c,pid)
        if not c.execute('SELECT 1 FROM gateway_versions WHERE id=? AND project_id=?',(vid,pid)).fetchone(): raise ValueError('Version mismatch')
        c.execute('CREATE TABLE IF NOT EXISTS scientific_kernel_runs(id TEXT PRIMARY KEY,version_id TEXT NOT NULL REFERENCES gateway_versions(id),payload TEXT NOT NULL,sha256 TEXT NOT NULL,created TEXT NOT NULL)')
        c.execute('INSERT INTO scientific_kernel_runs VALUES(?,?,?,?,?)',(rid,vid,raw,digest(raw),utc_now()))
    return rid

def history(db,pid,vid):
    import json
    with connect(db) as c:
        active(c,pid)
        if not c.execute('SELECT 1 FROM gateway_versions WHERE id=? AND project_id=?',(vid,pid)).fetchone(): raise ValueError('Version mismatch')
        if not c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='scientific_kernel_runs'").fetchone(): return []
        return [dict(id=r['id'],created=r['created'],payload=json.loads(r['payload']) if digest(r['payload'])==r['sha256'] else None) for r in c.execute('SELECT * FROM scientific_kernel_runs WHERE version_id=? ORDER BY rowid DESC',(vid,))]
