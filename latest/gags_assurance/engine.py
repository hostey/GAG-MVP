"""Version-scoped research assurance; never grants clinical or institutional approval."""
import hashlib, json, uuid, math
import numpy as np
import pandas as pd
from scipy.stats import beta
from gags_orchestrator.gateway import active, canonical, digest, connect, utc_now

CONTROLS = {'HC-01':'Human dignity','HC-02':'Scientific credibility','HC-03':'Fairness and inclusion','HC-04':'Safety and reliability','HC-05':'Privacy','HC-06':'Cybersecurity','HC-07':'Transparency','HC-08':'Accountability','HC-09':'Human oversight','HC-10':'Accessibility','HC-11':'Sustainability','HC-12':'Societal benefit'}

def interval(k,n):
    if not n: return None
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]

def metrics(y,p):
    n=len(y); pos=int(y.sum()); neg=n-pos; fn=int(((y==1)&(p==0)).sum()); fp=int(((y==0)&(p==1)).sum()); correct=n-fn-fp
    return {'n':n,'positive':pos,'negative':neg,'fn':fn,'fp':fp,'accuracy':correct/n,'accuracy_ci':interval(correct,n),'fnr':fn/pos if pos else None,'fnr_ci':interval(fn,pos),'fpr':fp/neg if neg else None}

def assess(frame,truth,pred,group,accuracy_target=.9,fnr_target=.1,access=None):
    if not 0<=accuracy_target<=1 or not 0<=fnr_target<=1: raise ValueError('Targets must be probabilities')
    if not 0<len(frame)<=50000 or truth==pred or group in (truth,pred): raise ValueError('Invalid columns or sample size')
    y,p=frame[truth],frame[pred]
    if not y.isin([0,1]).all() or not p.isin([0,1]).all(): raise ValueError('Labels must be binary 0/1 without missing values')
    if frame[group].isna().any(): raise ValueError('Missing subgroup labels')
    groups={str(g):metrics(x[truth],x[pred]) for g,x in frame.groupby(group)}
    if len(groups)>100: raise ValueError('Maximum 100 groups')
    m=metrics(y,p); f=[v['fnr'] for v in groups.values() if v['fnr'] is not None]
    def target(ci,t,minimum):
        if ci is None: return 'unresolved'
        if minimum: return 'supported' if ci[0]>=t else 'contradicted' if ci[1]<t else 'unresolved'
        return 'supported' if ci[1]<=t else 'contradicted' if ci[0]>t else 'unresolved'
    pathway={}
    for g,v in groups.items():
        if access is not None and v['fnr'] is not None:
            c=float(access[g]); a=v['fnr']
            if not 0<=c<=1: raise ValueError('Invalid access probability')
            pathway[g]={'assumed_access_constraint':c,'independence':a+c-a*c,'dependence_bounds':[max(a,c),min(1,a+c)]}
    return {'scientific':{'accuracy_target':accuracy_target,'fnr_target':fnr_target,'accuracy_claim':target(m['accuracy_ci'],accuracy_target,True),'fnr_claim':target(m['fnr_ci'],fnr_target,False),'method':'Marginal exact 95% binomial intervals; assumes independent cases; no multiplicity correction'},'model':m,'fairness':{'groups':groups,'fnr_gap':max(f)-min(f) if len(f)>=2 else None,'pathway_scenarios':pathway},'safety':{'missed_positive_cases':m['fn'],'stress_tests':'external predictions required'},'humanitas':{k:{'title':v,'status':'unresolved'} for k,v in CONTROLS.items()},'regulatory':{'status':'unresolved','source_candidates':['https://ndpc.gov.ng/','https://nafdac.gov.ng/'],'note':'Nigeria research leads only; applicability and current obligations require qualified review'},'societal':{'status':'unresolved','pathway_scenarios':pathway,'note':'Hypothetical access assumptions, not measured societal impact'},'recommendation':'Redesign' if m['accuracy']<accuracy_target or (m['fnr'] is not None and m['fnr']>fnr_target) else 'Conditional progression — research only','deployment_authorized':False}

def save(db,pid,vid,report,source):
    with connect(db) as c:
        active(c,pid)
        if not c.execute('SELECT 1 FROM gateway_versions WHERE id=? AND project_id=?',(vid,pid)).fetchone(): raise ValueError('Version mismatch')
        c.execute('CREATE TABLE IF NOT EXISTS assurance_runs(id TEXT PRIMARY KEY, version_id TEXT NOT NULL REFERENCES gateway_versions(id), payload TEXT NOT NULL, sha256 TEXT NOT NULL, created TEXT NOT NULL)')
        payload=canonical({'project_id':pid,'version_id':vid,'source_sha256':hashlib.sha256(source).hexdigest(),'report':report}); rid=str(uuid.uuid4())
        c.execute('INSERT INTO assurance_runs VALUES(?,?,?,?,?)',(rid,vid,payload,digest(payload),utc_now()))
    return rid

def history(db,pid,vid):
    with connect(db) as c:
        active(c,pid)
        if not c.execute('SELECT 1 FROM gateway_versions WHERE id=? AND project_id=?',(vid,pid)).fetchone(): raise ValueError('Version mismatch')
        if not c.execute("SELECT 1 FROM sqlite_master WHERE name='assurance_runs'").fetchone(): return []
        return [{'id':r['id'],'created':r['created'],'payload':json.loads(r['payload']) if digest(r['payload'])==r['sha256'] else None} for r in c.execute('SELECT * FROM assurance_runs WHERE version_id=? ORDER BY rowid DESC',(vid,))]
