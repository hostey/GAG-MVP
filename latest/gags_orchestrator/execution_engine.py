"""Version-scoped execution with isolated scientific and retrieval failures."""
import json, uuid
from .gateway import active, canonical, digest, connect, utc_now
from .capability_registry import route
from .statistical_assurance import assess

def execute(db,pid,vid,frame=None,truth=None,prediction=None,group=None,source_sha256=None,*,binary_confirmed=False,bootstrap=200):
    if bootstrap not in (0,200,500): raise ValueError('Unsupported bootstrap setting')
    with connect(db) as c:
        c.execute('BEGIN IMMEDIATE')
        active(c,pid)
        v=c.execute('SELECT * FROM gateway_versions WHERE id=? AND project_id=?',(vid,pid)).fetchone()
        if not v: raise ValueError('Version not found in selected venture')
        profile=json.loads(v['profile']); tasks=route(profile['kind'],binary_confirmed); errors={}; science=None; stats=None; reports=[]
        if frame is not None and tasks['binary_classifier']!='evidence_required': raise ValueError('Confirm compatible binary AI task before uploading predictions')
        if frame is not None:
            try:
                from gags_investigation import evaluate_binary_classifier
                if len(frame)>50000: raise ValueError('Maximum 50,000 rows')
                science=evaluate_binary_classifier(frame,truth,prediction,group,n_bootstrap=0,seed=42,dataset_label='gateway upload')
                canonical(science); tasks['binary_classifier']='computed_unreviewed'
            except Exception as e:
                science=None; tasks['binary_classifier']='failed'; errors['binary_classifier']=str(e)[:500]
            if science is not None:
                try:
                    stats=assess(science)
                    tasks['uncertainty']='insufficient_support' if not stats['eligible_for_bootstrap'] else 'not_requested'
                    if stats['eligible_for_bootstrap'] and bootstrap:
                        candidate=evaluate_binary_classifier(frame,truth,prediction,group,n_bootstrap=bootstrap,seed=42,dataset_label='gateway upload')
                        canonical(candidate); science=candidate
                        tasks['uncertainty']='computed_unreviewed' if all((x.get('bootstrap_95') or {}).get('valid_resamples',0)>=.95*bootstrap for x in science['disparities'].values()) else 'insufficient_resamples'
                except Exception as e:
                    tasks['uncertainty']='failed'; errors['uncertainty']=str(e)[:500]
            else: tasks['uncertainty']='dependency_blocked'
        try:
            seen=set()
            for r in c.execute('SELECT id,report_type,payload,sha256,created_at FROM project_reports WHERE project_id=? ORDER BY created_at DESC,rowid DESC',(pid,)):
                if r['report_type'] in seen: continue
                seen.add(r['report_type']); valid=digest(r['payload'])==r['sha256']; payload=None
                if valid:
                    try: payload=json.loads(r['payload']); canonical(payload)
                    except (ValueError,TypeError): valid=False; payload=None
                reports.append({'id':r['id'],'type':r['report_type'],'created':r['created_at'],'sha256':r['sha256'],'integrity':'matched' if valid else 'invalid','status':'version_unlinked_unreviewed' if valid else 'blocked','payload':payload})
            tasks['commercial_retrieval']='retrieved_unreviewed' if reports and all(r['status']!='blocked' for r in reports) else 'partial_or_blocked' if reports else 'evidence_required'
        except Exception as e:
            tasks['commercial_retrieval']='failed'; errors['commercial_retrieval']=str(e)[:500]
        result={'schema':2,'project_id':pid,'version_id':vid,'version':v['version'],'profile':profile,'tasks':tasks,'scientific':science,'statistical_assurance':stats,'uploaded_csv_sha256':source_sha256,'commercial_reports':reports,'errors':errors,'decision':'not_assessed','governed_reliance':False,'limitations':['Dataset provenance and applicability are operator-declared.','Historical reports are not version-linked or independently reviewed.','No deployment, investment or safety approval.','Bootstrap screening is heuristic; observational metrics are not causal.']}
        raw=canonical(result); rid=str(uuid.uuid4()); c.execute('INSERT INTO gateway_runs VALUES (?,?,?,?,?)',(rid,vid,raw,digest(raw),utc_now()))
    return rid
